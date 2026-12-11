# Milestone 3 simulation

This directory contains the supplied simulation implementation, three generated
datasets, model checkpoints, participant-level scores, figures, and an executed
notebook. These are synthetic experiments; no human-participant recordings are
included here.

## Inspect the archived experiment

Open `Milestone3.ipynb` from either the repository root or this directory. Its
saved outputs are the original submitted execution, not a fresh execution of the
repackaged repository. Re-running cells reads `results/` and runs the displayed
checks. The original report source is `report/Milestone3.tex`; compile from
`report/`, where the accompanying figures are located.

## Reproduce

From the repository root, run:

```bash
cd simulation
python -m pip install -r requirements.txt
python checks.py --out ../generated/simulation_checks.json
python joint_experiment.py --out ../generated/simulation --epochs 160
python additional_experiments.py mlp --out ../generated/simulation
python additional_experiments.py null --out ../generated/simulation
python analyze.py --out ../generated/simulation
```

Use Python 3.12 to match the recorded interpreter. The installation ranges in
`requirements.txt` allow the package resolver to select compatible dependencies;
`requirements-recorded.txt` and `environment.json` preserve the exact recorded
versions. The range-based environment has not been used to repeat the full
training run during packaging. CPU execution is supported. Installation, initial
Numba compilation, and training add runtime.

The explicit output paths above keep reruns separate from the archived `results/`.
The experiment and analysis scripts retain their original `results/` defaults,
so always supply `--out` when regenerating outputs. Reusing a generated output
directory replaces its earlier generated files.

For numerical reanalysis without training, copy the archived results into a
separate generated directory and run `analyze.py --out` against that copy.
`analyze.py` requires NumPy and Matplotlib. Full model execution and `checks.py`
also require SciPy, PyTorch, and Numba.

## Contents

- `joint_experiment.py`: simulator, state-space model, linear baselines, CNN VAE,
  and staged hybrid imputer.
- `window_models.py`: PPCA and CNN VAE implementations.
- `additional_experiments.py`: MLP VAE and null/effect checks.
- `checks.py`: conditioning, masking, forecast ordering, and gradient checks.
- `analyze.py`: participant aggregation, bootstrap intervals, and figures.
- `results/`: generated data, masks, stimulus inputs, partitions, parameters,
  training histories, participant scores, and summaries.
- `checks_results.json`: archived full implementation-check results.

## Scope and interpretation

This is a new simulation comparison that combines the team's proposed methods.
It is not a replication of each earlier individual experiment or a StudyForrest
processing pipeline. The reduced state-space model resets every 16 seconds, uses
AR(1) fast dynamics, and shares nuisance covariance across input variants.
Synthetic story-index holdouts do not establish generalization to unseen real
narratives.

The hybrid improves on interpolation and PPCA but not on SSM-ST alone. Its
correction weight is zero in four of six fits. SSM-ST interval coverage is 96.4%
for nominal 90% intervals. The hybrid has no fitted joint likelihood or calibrated
intervals. All evaluation gaps are hidden from both stages.

## Provenance and verification

All 89 entries in the supplied archive's checksum manifest were verified before
packaging. `SHA256.original.json` preserves that original manifest; it describes
the supplied archive, not this directory after documentation, notebook bootstrap,
and check-output-path edits. Refer to the repository's current file manifest for
checksums of the packaged files. Numeric results and checkpoints are preserved.

`../docs/simulation_math_validation.json` records an additional local check of
the original NumPy/SciPy function definitions with Numba decorators disabled in
memory. It verifies Gaussian conditioning, masking, forecast ordering, artificial
gaps, and exact regeneration of the seed-17 dataset. It is not a fresh execution
of the complete PyTorch-dependent `checks.py` suite or the training experiments.
