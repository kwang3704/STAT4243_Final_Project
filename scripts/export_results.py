"""Export the empirical score table after independent test-score verification.

Training and validation errors are copied from the archived run. Test errors are
recomputed from saved raw-unit reconstruction arrays by verify_results.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from verify_results import MODELS, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root")
    args = parser.parse_args()
    verified = validate(args.root)
    metrics = json.loads((args.root / "verified_results/metrics.json").read_text())
    output = args.root / "generated/empirical_results.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "train_rmse", "validation_rmse", "test_rmse", "metric", "units", "train_validation_source", "test_source"]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model in MODELS:
            split = metrics[model]["splits"]
            writer.writerow({"model": model,
                             "train_rmse": split["train"]["participant_macro_rmse_raw_pupil_units"],
                             "validation_rmse": split["validation"]["participant_macro_rmse_raw_pupil_units"],
                             "test_rmse": verified["models"][model]["test_rmse"],
                             "metric": "participant-macro observed-input reconstruction RMSE",
                             "units": "recorded arbitrary pupil units",
                             "train_validation_source": "archived metrics.json",
                             "test_source": "recomputed from saved reconstruction arrays"})
    print(output)


if __name__ == "__main__":
    main()
