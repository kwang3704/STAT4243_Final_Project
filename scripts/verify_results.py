"""Verify archived empirical results without fitting models.

Test errors are recomputed from saved reconstructions in recorded pupil units.
Only the original observed positions are scored. Each participant receives equal
weight after pooling that participant's observed positions across windows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


MODELS = ("masked_rank4", "ppca", "vae_mlp_seed17", "vae_mlp_seed29", "vae_mlp_seed43")
SPLITS = {"train": (1, 229, 10, 32390), "validation": (2, 274, 13, 39578),
          "test": (3, 272, 12, 39883)}
ATOL = 1e-8
RTOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(np.isfinite(actual) and np.isfinite(expected), f"Nonfinite value: {label}")
    require(np.isclose(actual, expected, rtol=RTOL, atol=ATOL),
            f"{label}: recomputed {actual:.15g}, archived {expected:.15g}")


def load_npz(path):
    with np.load(path, allow_pickle=False) as file:
        return {name: file[name] for name in file.files}


def validate(root):
    """Return a JSON-serializable validation record; raise on any mismatch."""
    root = Path(root).resolve()
    data_path = root / "data/windows.npz"
    data = load_npz(data_path)
    saved = load_npz(root / "verified_results/test_reconstructions_and_latents.npz")
    fixed = load_npz(root / "verified_results/immutable_split_and_scaling.npz")
    metrics = json.loads((root / "verified_results/metrics.json").read_text())
    config = json.loads((root / "verified_results/config.json").read_text())
    x, mask = data["X"], data["mask"]
    require(x.shape == (775, 160), "Unexpected window array shape")
    require(mask.shape == x.shape and mask.dtype == np.bool_, "Invalid observation mask")
    require(np.array_equal(mask, np.isfinite(x)), "Mask and finite-value pattern disagree")
    require(np.all(np.isnan(x[~mask])), "Missing pupil values must be NaN")
    require(np.all(mask.sum(axis=1) >= 128), "A window fails the 80% observation criterion")
    for name in ("participant", "segment", "start_s", "split"):
        require(data[name].shape == (len(x),), f"Unexpected {name} shape")
    require(set(np.unique(data["split"])) == set(SPLITS), "Unexpected split labels")
    identities = list(zip(data["participant"].tolist(), data["segment"].tolist(), data["start_s"].tolist()))
    require(len(set(identities)) == len(identities), "Duplicate window identity")
    require(np.isfinite(data["start_s"]).all(), "Nonfinite window start")
    source_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    require(source_hash == config["data_sha256"], "Input data checksum differs from archived run")
    for name in ("participant", "segment", "start_s"):
        require(np.array_equal(data[name], fixed[name]), f"Immutable {name} record differs")

    split_records = {}
    indices = {}
    for split, (run, n_windows, n_people, n_observed) in SPLITS.items():
        ix = np.flatnonzero(data["split"] == split)
        indices[split] = ix
        people = np.unique(data["participant"][ix])
        observed = int(mask[ix].sum())
        require(np.array_equal(ix, fixed[f"{split}_indices"]), f"{split} index mismatch")
        require(np.all(data["segment"][ix] == run), f"{split} contains an unexpected movie run")
        require((len(ix), len(people), observed) == (n_windows, n_people, n_observed),
                f"{split} sample counts differ from the archived design")
        record = {"windows": len(ix), "participants": len(people), "observed_positions": observed,
                  "participant_ids": people.astype(int).tolist(), "movie_run": run}
        for model in MODELS:
            summary = metrics[model]["splits"][split]
            for name in ("windows", "participants", "observed_positions", "participant_ids"):
                require(record[name] == summary[name], f"{model}/{split}/{name} mismatch")
            close(float(mask[ix].mean()), summary["observed_fraction"], f"{model}/{split}/observed_fraction")
        split_records[split] = record

    observed_train = x[indices["train"]][mask[indices["train"]]]
    mean, sd = float(observed_train.mean()), float(observed_train.std(ddof=0))
    require(sd > 0, "Nonpositive training scale")
    close(mean, float(fixed["global_mean"]), "training mean in immutable record")
    close(sd, float(fixed["global_sd"]), "training SD in immutable record")
    close(mean, config["global_training_mean_raw_pupil_units"], "training mean in configuration")
    close(sd, config["global_training_standard_deviation_raw_pupil_units"], "training SD in configuration")

    test = indices["test"]
    require(np.array_equal(saved["test_indices"], test), "Reconstruction test indices differ")
    require(np.array_equal(saved["X_test_raw"], x[test], equal_nan=True), "Saved test targets differ")
    require(np.array_equal(saved["mask_test"], mask[test]), "Saved test masks differ")
    for name in ("participant", "segment", "start_s"):
        require(np.array_equal(saved[f"{name}_test"], data[name][test]), f"Saved test {name} differs")
    with (root / "verified_results/heldout_perparticipant_rmse.csv").open(newline="") as handle:
        archived_rows = list(csv.DictReader(handle))
    archived_people = {((f"vae_mlp_seed{row['seed']}" if row["model"] == "vae_mlp" else row["model"]),
                        int(row["participant"])): row for row in archived_rows}
    require(len(archived_people) == len(archived_rows) == len(MODELS) * len(np.unique(data["participant"][test])),
            "Unexpected or duplicate participant metric rows")

    results = {}
    for model in MODELS:
        prediction = saved[f"reconstruction_{model}_raw"]
        require(prediction.shape == x[test].shape, f"{model}: reconstruction shape differs")
        require(np.isfinite(prediction).all(), f"{model}: nonfinite reconstruction")
        participant_records = []
        for person in np.unique(data["participant"][test]):
            rows = data["participant"][test] == person
            observed = mask[test][rows]
            errors = (prediction[rows] - x[test][rows])[observed]
            rmse, mae = float(np.sqrt(np.mean(errors ** 2))), float(np.mean(np.abs(errors)))
            archived = archived_people[(model, int(person))]
            require(archived["split"] == "test", "Participant table contains a non-test row")
            require(int(archived["windows"]) == int(rows.sum()), "Participant window count differs")
            require(int(archived["observed_positions"]) == len(errors), "Participant observation count differs")
            for label, actual in (("rmse_raw_pupil_units", rmse), ("mae_raw_pupil_units", mae),
                                  ("rmse_standardized", rmse / sd), ("mae_standardized", mae / sd)):
                close(actual, float(archived[label]), f"{model}/participant-{person}/{label}")
            participant_records.append({"participant": int(person), "windows": int(rows.sum()),
                                        "observed_positions": len(errors), "rmse": rmse, "mae": mae})
        macro = float(np.mean([r["rmse"] for r in participant_records]))
        macro_mae = float(np.mean([r["mae"] for r in participant_records]))
        pooled_errors = (prediction - x[test])[mask[test]]
        pooled_rmse = float(np.sqrt(np.mean(pooled_errors ** 2)))
        window_mean = float(np.mean([np.sqrt(np.mean((pred[observed] - target[observed]) ** 2))
                                     for pred, target, observed in zip(prediction, x[test], mask[test])]))
        reported = metrics[model]["splits"]["test"]
        for label, actual in (("participant_macro_rmse_raw_pupil_units", macro),
                              ("participant_macro_rmse_standardized", macro / sd),
                              ("participant_macro_mae_raw_pupil_units", macro_mae),
                              ("pooled_rmse_raw_pupil_units", pooled_rmse),
                              ("window_mean_rmse_raw_pupil_units", window_mean)):
            close(actual, reported[label], f"{model}/test/{label}")
        results[model] = {"test_rmse": macro, "reported_test_rmse": reported["participant_macro_rmse_raw_pupil_units"],
                          "absolute_difference": abs(macro - reported["participant_macro_rmse_raw_pupil_units"]),
                          "pooled_test_rmse": pooled_rmse, "per_participant": participant_records}
    vae = [results[f"vae_mlp_seed{seed}"]["test_rmse"] for seed in (17, 29, 43)]
    return {"status": "passed", "scope": "Saved data, partition/scaling records, and observed-input test reconstruction scores; no retraining or simulation validation.",
            "data_sha256": source_hash, "relative_tolerance": RTOL, "absolute_tolerance": ATOL,
            "splits": split_records, "training_mean": mean, "training_sd": sd,
            "models": results, "vae_seed_mean_test_rmse": float(np.mean(vae)),
            "vae_seed_sd_test_rmse": float(np.std(vae, ddof=1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root")
    args = parser.parse_args()
    output = args.root / "generated/validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = validate(args.root)
    except (ValueError, KeyError, OSError) as exc:
        output.write_text(json.dumps({"status": "failed", "error": str(exc)}, indent=2) + "\n")
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    output.write_text(json.dumps(result, indent=2) + "\n")
    for model, score in result["models"].items():
        print(f"{model}: test participant-macro RMSE = {score['test_rmse']:.6f}")
    print(f"Passed: 775 windows; all five test reconstruction scores agree with archived metrics.\n{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
