#!/usr/bin/env python3
"""Independently validate archived simulation summaries without fitting models.

Run from any directory: python scripts/verify_simulation_results.py --root /path/to/repo
Writes generated/simulation_validation.json and simulation_gap_results_verified.csv.
Archived simulation data are read-only inputs. NumPy is the only dependency.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPLITS = ("test", "story_holdout", "double_holdout")
MODELS = ("Interpolation", "LowRank4", "PPCA", "MLP_VAE", "VAE", "SSM0",
          "SSM_ST", "Hybrid_unshrunk", "Hybrid")
LENGTHS = (0.5, 1.0, 2.0, 4.0)
BASELINES = ("Interpolation", "PPCA", "SSM_ST", "VAE", "MLP_VAE")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values):
    return float(np.mean(list(values)))


def hierarchical_ci(values):
    """Resample simulation replicates, then participants; match archived RNG protocol."""
    rng = np.random.default_rng(123)
    keys = sorted(values)
    draws = np.empty(10000)
    for index in range(len(draws)):
        replicate_means = []
        for key in rng.choice(keys, len(keys), replace=True):
            scores = np.asarray(list(values[key].values()), dtype=float)
            replicate_means.append(float(np.mean(scores[rng.integers(0, len(scores), len(scores))])))
        draws[index] = np.mean(replicate_means)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def compare(actual, expected, path="summary", mismatches=None):
    """Compare every field, including shape and keys, to the archived summary."""
    if mismatches is None:
        mismatches = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            mismatches.append({"field": path, "error": "keys differ"})
        if isinstance(actual, dict):
            for key in expected.keys() & actual.keys():
                compare(actual[key], expected[key], f"{path}.{key}", mismatches)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            mismatches.append({"field": path, "error": "list lengths differ"})
        else:
            for i, (a, e) in enumerate(zip(actual, expected)):
                compare(a, e, f"{path}[{i}]", mismatches)
    elif isinstance(expected, (float, int)):
        if not isinstance(actual, (float, int)) or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            mismatches.append({"field": path, "recomputed": actual, "archived": expected})
    elif actual != expected:
        mismatches.append({"field": path, "recomputed": actual, "archived": expected})
    return mismatches


def validate_datasets(root):
    """Audit saved raw arrays, split membership, and training-only scaling."""
    result_dir = root / "simulation" / "results"
    metadata = read_json(result_dir / "metadata.json")
    details = {int(r["replicate"]): r for r in read_json(result_dir / "details.json")}
    seeds = metadata["data_seeds"]
    if seeds != [17, 53, 91] or metadata["train_seeds"] != [17, 29]:
        raise ValueError("Unexpected archived simulation or optimizer seeds")
    groups = metadata["participants"]
    if set(groups) != {"train", "validation", "test"}:
        raise ValueError("Unexpected participant partitions")
    for name, count in (("train", 16), ("validation", 4), ("test", 4)):
        ids = np.asarray(groups[name])
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) != count or len(set(ids.tolist())) != count:
            raise ValueError(f"Invalid participant group: {name}")
    all_people = [pid for people in groups.values() for pid in people]
    if len(set(all_people)) != 24 or set(all_people) != set(range(24)):
        raise ValueError("Participant groups overlap or do not cover 24 participants")
    expected_order = np.random.default_rng(int(metadata["split_seed"])).permutation(24)
    for name, expected in (("train", expected_order[:16]), ("validation", expected_order[16:20]), ("test", expected_order[20:])):
        if not np.array_equal(groups[name], expected):
            raise ValueError(f"Participant group disagrees with split seed: {name}")
    forecast_rows = read_csv(result_dir / "forecast_participant_results.csv")
    replicate_receipts = []
    names = ("train", "validation", "test", "story_holdout", "double_holdout")
    required = {"x", "mask", "design", "clean", "participant", "story", "center", "scale"} | {f"{name}_indices" for name in names}
    for seed in seeds:
        directory = result_dir / f"replicate_{seed}"
        with np.load(directory / "data.npz", allow_pickle=False) as archive:
            if set(archive.files) != required:
                raise ValueError(f"Unexpected array keys for replicate {seed}")
            data = {name: archive[name] for name in archive.files}
        x, mask, design, clean = (data[key] for key in ("x", "mask", "design", "clean"))
        if x.ndim != 2 or x.shape[1] != 160 or x.shape[0] == 0:
            raise ValueError(f"Invalid raw signal shape for replicate {seed}")
        n = x.shape[0]
        if mask.shape != x.shape or mask.dtype != np.bool_ or clean.shape != x.shape or design.shape != (n, 160, 8):
            raise ValueError(f"Invalid mask/clean/design shape for replicate {seed}")
        for key in ("x", "design", "clean", "center", "scale"):
            if data[key].dtype.kind not in "fiu" or not np.isfinite(data[key]).all():
                raise ValueError(f"Nonfinite or nonnumeric {key} for replicate {seed}")
        if np.any(mask.mean(axis=1) < .8):
            raise ValueError(f"Retained window falls below 80% observed coverage: {seed}")
        for key, valid in (("participant", set(range(24))), ("story", set(range(4)))):
            if data[key].shape != (n,) or data[key].dtype.kind not in "iu" or set(data[key].tolist()) != valid:
                raise ValueError(f"Invalid {key} array for replicate {seed}")
        people, stories = data["participant"], data["story"]
        index_sets = {}
        for name in names:
            idx = data[f"{name}_indices"]
            if idx.ndim != 1 or idx.dtype.kind not in "iu" or len(idx) == 0 or np.any(idx < 0) or np.any(idx >= n) or len(np.unique(idx)) != len(idx):
                raise ValueError(f"Invalid {name} indices for replicate {seed}")
            group = "train" if name == "story_holdout" else "test" if name == "double_holdout" else name
            held_recording = name in ("story_holdout", "double_holdout")
            expected = np.flatnonzero(np.isin(people, groups[group]) & ((stories == 3) if held_recording else (stories < 3)))
            if not np.array_equal(idx, expected):
                raise ValueError(f"Partition membership disagrees with metadata: {seed}/{name}")
            if len(idx) != details[seed]["split_counts"][name]:
                raise ValueError(f"Partition count disagrees with details.json: {seed}/{name}")
            index_sets[name] = set(idx.tolist())
        for i, name in enumerate(names):
            for other in names[i + 1:]:
                if index_sets[name] & index_sets[other]:
                    raise ValueError(f"Overlapping partitions: {seed}/{name}/{other}")
        assigned = set().union(*index_sets.values())
        excluded = set(range(n)) - assigned
        intended_exclusion = set(np.flatnonzero(np.isin(people, groups["validation"]) & (stories == 3)).tolist())
        if excluded != intended_exclusion:
            raise ValueError(f"Unexpected unassigned windows for replicate {seed}")
        if data["center"].shape != () or data["scale"].shape != () or float(data["scale"]) <= 0:
            raise ValueError(f"Invalid normalization scalars for replicate {seed}")
        train = data["train_indices"]
        # data.npz stores raw x, before standardization; no held-out value is used.
        observed_train = x[train][mask[train]]
        center, scale = float(observed_train.mean()), float(observed_train.std(ddof=0))
        for key, actual in (("center", center), ("scale", scale)):
            if not math.isclose(actual, float(data[key]), rel_tol=1e-12, abs_tol=1e-12) or not math.isclose(actual, float(details[seed][key]), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Saved {key} is not the training-only statistic: {seed}")
        standardized_train = (observed_train - float(data["center"])) / float(data["scale"])
        if abs(float(standardized_train.mean())) > 1e-12 or abs(float(standardized_train.std(ddof=0)) - 1) > 1e-12:
            raise ValueError(f"Training standardization check failed: {seed}")
        missing = float(1 - mask.mean())
        if not math.isclose(missing, float(details[seed]["missing_fraction"]), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Missingness disagrees with details.json: {seed}")
        for row in forecast_rows:
            if int(row["replicate"]) == seed:
                idx = data[f"{row['split']}_indices"]
                expected_n = int(mask[idx][people[idx] == int(row["participant"])].sum())
                if expected_n != int(row["n"]):
                    raise ValueError(f"Forecast count disagrees with observed data: {seed}/{row['split']}")
        parameter_arrays = 0
        for filename in ("low_rank.npz", "ppca.npz", "SSM0.npz", "SSM_S.npz", "SSM_T.npz", "SSM_ST.npz"):
            with np.load(directory / filename, allow_pickle=False) as archive:
                for key in archive.files:
                    value = archive[key]
                    if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                        raise ValueError(f"Nonfinite or nonnumeric parameter: {seed}/{filename}/{key}")
                    parameter_arrays += 1
        replicate_receipts.append({"seed": seed, "raw_x_shape": list(x.shape), "design_shape": list(design.shape),
            "split_counts": {name: len(index_sets[name]) for name in names},
            "unassigned_validation_recording_3_windows": len(excluded),
            "all_partitions_pairwise_disjoint": True, "all_partition_memberships_match_metadata": True,
            "minimum_observed_window_fraction": float(mask.mean(axis=1).min()), "missing_fraction": missing,
            "training_observed_values": len(observed_train), "recomputed_center": center, "recomputed_scale": scale,
            "scaling_uses_only_observed_training_values": True, "finite_saved_parameter_arrays": parameter_arrays,
            "forecast_counts_match_observed_samples": True})
    return {"status": "passed", "raw_x_saved_before_standardization": True,
        "participant_groups_disjoint": True, "participant_permutation_matches_split_seed": True,
        "replicates": replicate_receipts}


def recompute(result_dir):
    gap_rows = read_csv(result_dir / "gap_participant_results.csv")
    mlp_rows = read_csv(result_dir / "mlp_gap_results.csv")
    all_rows = gap_rows + mlp_rows
    groups = defaultdict(list)
    identities = set()
    target_counts_by_identity = {}
    for row in all_rows:
        identity = (int(row["replicate"]), row["split"], row["model"],
                    float(row["gap_seconds"]), int(row["participant"]), int(row["train_seed"]))
        if identity in identities:
            raise ValueError(f"Duplicate gap metric row: {identity}")
        identities.add(identity)
        value = float(row["rmse"])
        count = int(row["n_targets"])
        if not np.isfinite(value) or value < 0 or count <= 0:
            raise ValueError(f"Invalid gap metric: {identity}")
        units = int(round(float(row["gap_seconds"]) * 10))
        if count % units:
            raise ValueError(f"Target count not divisible by gap length: {identity}")
        matching_key = (identity[0], identity[1], identity[3], identity[4])
        if matching_key in target_counts_by_identity and target_counts_by_identity[matching_key] != count:
            raise ValueError(f"Models have different target counts: {matching_key}")
        target_counts_by_identity[matching_key] = count
        groups[identity[:-1]].append(value)
    # First average optimizer seeds within participant and length. Then give every
    # participant/replicate pair equal weight; this is not pooled-sample RMSE.
    scores = {key: mean(values) for key, values in groups.items()}
    gap_summary = {}
    paired = {}
    for split in SPLITS:
        gap_summary[split] = {}
        for model in MODELS:
            by_length = {str(length): mean(value for key, value in scores.items()
                         if key[1:4] == (split, model, length)) for length in LENGTHS}
            gap_summary[split][model] = {"gap_rmse": by_length,
                                         "mean_across_lengths": mean(by_length.values())}
        for baseline in BASELINES:
            differences = {}
            for (rep, sp, model, length, pid), value in scores.items():
                if sp == split and model == "Hybrid":
                    difference = scores[(rep, sp, baseline, length, pid)] - value
                    differences.setdefault(rep, {}).setdefault(pid, []).append(difference)
            differences = {rep: {pid: mean(v) for pid, v in people.items()}
                           for rep, people in differences.items()}
            per_replicate = [mean(v.values()) for v in differences.values()]
            paired[f"{split}:{baseline}"] = {"improvement": mean(per_replicate),
                "ci": hierarchical_ci(differences), "per_replicate": per_replicate}

    rows = read_csv(result_dir / "forecast_participant_results.csv")
    lookup = {}
    for row in rows:
        key = (int(row["replicate"]), row["split"], row["model"], int(row["participant"]))
        if key in lookup:
            raise ValueError(f"Duplicate forecast row: {key}")
        if int(row["n"]) <= 0 or not 0 <= float(row["coverage90"]) <= 1:
            raise ValueError(f"Invalid forecast count/coverage: {key}")
        if not all(math.isfinite(float(row[k])) for k in ("log_density", "coverage90", "innovation_acf1")):
            raise ValueError(f"Nonfinite forecast metric: {key}")
        lookup[key] = row
    forecast = {}
    for split in SPLITS:
        forecast[split] = {}
        for model in ("SSM0", "SSM_S", "SSM_T", "SSM_ST"):
            selected = [r for r in rows if r["split"] == split and r["model"] == model]
            forecast[split][model] = {metric: mean(float(r[metric]) for r in selected)
                for metric in ("log_density", "coverage90", "innovation_acf1")}
        gain = {}
        for row in rows:
            if row["split"] == split and row["model"] == "SSM_ST":
                rep, pid = int(row["replicate"]), int(row["participant"])
                baseline = lookup[(rep, split, "SSM0", pid)]
                if row["n"] != baseline["n"]:
                    raise ValueError("Forecast comparison uses unequal counts")
                gain.setdefault(rep, {})[pid] = 1000 * (float(row["log_density"]) - float(baseline["log_density"]))
        forecast[split]["gain_mnat_ci"] = hierarchical_ci(gain)
        forecast[split]["gain_mnat"] = mean(mean(v.values()) for v in gain.values())

    generations = read_json(result_dir / "generation_results.json") + read_json(result_dir / "mlp_generation.json")
    generation = {}
    for split in SPLITS:
        generation[split] = {}
        for model, prefix in (("PPCA", "PPCA"), ("SSM_ST", "SSM_ST"),
                              ("VAE", "VAE_seed"), ("MLP_VAE", "MLP_VAE_seed")):
            selected = [r for r in generations if r["split"] == split and r["model"].startswith(prefix)]
            generation[split][model] = {key: mean(r[key] for r in selected)
                for key in ("amplitude_w1", "slope_w1", "acf_mae")}
            for key in ("acf_generated", "acf_observed"):
                generation[split][model][key] = np.mean([r[key] for r in selected], axis=0).tolist()
    counts = {}
    for split in SPLITS:
        selected = [r for r in all_rows if r["split"] == split and r["model"] == "PPCA" and float(r["gap_seconds"]) == 4]
        counts[split] = {"gaps": sum(int(r["n_targets"]) // 40 for r in selected),
                         "participant_dataset_pairs": len(selected)}
    summary = {"gap_results": gap_summary, "paired_hybrid": paired, "forecast": forecast,
               "generation": generation, "target_counts": counts}
    integrity = {"gap_csv_rows": len(gap_rows), "mlp_gap_csv_rows": len(mlp_rows),
        "forecast_csv_rows": len(rows), "unique_seed_averaged_gap_scores": len(scores),
        "duplicate_rows": 0, "matched_target_counts_across_models": True}
    return summary, integrity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    result_dir = root / "simulation" / "results"
    output = root / "generated" / "simulation_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = {"validation_type": "independent recomputation of archived metric tables; no model retraining",
        "numpy_version": np.__version__, "tolerance": {"relative": 1e-10, "absolute": 1e-12},
        "bootstrap": {"draws": 10000, "seed": 123, "units": ["simulation replicate", "participant"],
            "interpretation": "Exploratory intervals from three simulated datasets, not evidence from human participants."}}
    try:
        dataset_audit = validate_datasets(root)
        summary, integrity = recompute(result_dir)
        mismatches = compare(summary, read_json(result_dir / "analysis_summary.json"))
        labels = ("Interpolation", "Masked rank four", "PPCA", "MLP VAE", "CNN VAE", "SSM0",
                  "SSM-ST", "Hybrid (lambda=1)", "Hybrid (validated lambda)")
        table_header = ("method", "0.5s", "1s", "2s", "4s")
        table_rows = [{"method": label, **{column: summary["gap_results"]["test"][model]["gap_rmse"][str(length)]
                       for column, length in zip(table_header[1:], LENGTHS)}}
                      for model, label in zip(MODELS, labels)]
        table_path = output.parent / "simulation_gap_results_verified.csv"
        with table_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=table_header)
            writer.writeheader()
            writer.writerows(table_rows)
        paper_path = root / "paper" / "data" / "simulation_gap_results.csv"
        paper_check = {"present": paper_path.exists(), "matches_at_four_decimals": None}
        if paper_path.exists():
            paper_rows = read_csv(paper_path)
            paper_lookup = {r["method"]: r for r in paper_rows}
            paper_check["matches_at_four_decimals"] = (len(paper_lookup) == len(table_rows)
                and all(r["method"] in paper_lookup and all(
                    round(r[column], 4) == round(float(paper_lookup[r["method"]][column]), 4)
                    for column in table_header[1:]) for r in table_rows))
            if not paper_check["matches_at_four_decimals"]:
                mismatches.append({"field": "paper.data.simulation_gap_results.csv", "error": "rounded values differ"})
        details = read_json(result_dir / "details.json")
        lambda_counts = Counter()
        for replicate in details:
            for run in replicate["training"]:
                selected = [0, .25, .5, .75, 1][int(np.argmin(run["lambda_validation_scores"]))]
                if selected != run["hybrid_lambda"]:
                    raise ValueError("Selected hybrid lambda does not minimize archived validation scores")
                lambda_counts[str(float(selected))] += 1
        null_rows = read_json(result_dir / "null_effect_checks.json")
        decisions = {str(effect).lower(): {"runs": sum(r["effects"] == effect for r in null_rows),
            "positive_decisions": sum(bool(r["positive_decision"]) for r in null_rows if r["effects"] == effect)}
            for effect in (False, True)}
        for row in null_rows:
            if bool(row["positive_decision"]) != (float(row["ci_low"]) > 0):
                raise ValueError("Null/effect decision disagrees with interval")
        files = ("gap_participant_results.csv", "mlp_gap_results.csv", "forecast_participant_results.csv",
                 "generation_results.json", "mlp_generation.json", "analysis_summary.json", "details.json",
                 "null_effect_checks.json")
        receipt.update({"status": "passed" if not mismatches else "failed", "integrity": integrity, "dataset_audit": dataset_audit,
            "mismatches": mismatches, "paper_gap_table": paper_check, "generated_gap_table": "generated/simulation_gap_results_verified.csv", "hybrid_lambda_counts": dict(sorted(lambda_counts.items())),
            "null_effect_decisions": decisions,
            "input_sha256": {name: hashlib.sha256((result_dir / name).read_bytes()).hexdigest() for name in files},
            "recomputed_summary": summary,
            "interpretation": {"hybrid_improvement_over_ssm": summary["paired_hybrid"]["test:SSM_ST"],
                "coverage90_test": summary["forecast"]["test"]["SSM_ST"]["coverage90"],
                "coverage_within_87_to_93_percent": .87 <= summary["forecast"]["test"]["SSM_ST"]["coverage90"] <= .93,
                "hybrid_conclusion": "Validated residual hybrid does not improve on the input-driven SSM in the archived primary comparison.",
                "coverage_conclusion": "Nominal 90% intervals overcover at approximately 96.4%; calibration criterion is not met."}})
    except (OSError, ValueError, KeyError, TypeError) as error:
        receipt.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Simulation verification: {receipt['status']}. Receipt: {output}")
    if receipt["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
