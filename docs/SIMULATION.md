# Milestone 3 simulation

The simulation benchmarks concealed-gap recovery, sequential prediction and temporal generation separately from empirical observed-input reconstruction. It uses synthetic pupil-like signals, not additional human observations. The source and saved execution are provided under `simulation/`.

## Dataset and partitions

Each of three dataset seeds (17, 53, 91) generates 24 synthetic participants with four 192-second recordings at 10 Hz. Retained windows contain 160 positions over 16 seconds and require at least 80% native validity. A fixed participant permutation with seed 2026 assigns 16 participants to training, four to validation and four to testing.

| Dataset seed | Retained windows | Training | Validation | Test | Recording-index holdout | Double holdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 937 | 477 | 112 | 116 | 157 | 36 |
| 53 | 937 | 465 | 116 | 112 | 165 | 41 |
| 91 | 908 | 452 | 112 | 113 | 156 | 39 |

Training, validation and primary test sets use recording indices 0–2. The recording-index holdout uses index 3 from training participants, and the double holdout uses index 3 from test participants. Remaining windows are outside these evaluation sets. The source calls the recording-index field `story`; it does not represent an independent real narrative. Center and scale are computed only from native observed training entries.

Each `results/replicate_*/data.npz` includes:

| Array | Meaning |
| --- | --- |
| `x`, `mask` | Synthetic observations before standardization and native validity mask |
| `design` | Eight known input features per position: three sustained and five transient |
| `clean` | Synthetic signal without observation noise; retained for diagnostics |
| `participant`, `story` | Synthetic participant and recording-index identifiers |
| `center`, `scale` | Observed training mean and standard deviation |
| `*_indices` | Explicit window indices for each partition |

Artificial gaps span 5, 10, 20 or 40 positions (0.5, 1, 2 or 4 seconds). Targets are originally observed values, withheld before inference. The shared gap generator selects a valid 44-position stretch and centers each gap within it. Each gap length has 330 primary-test gaps, 463 recording-index holdout gaps and 114 double-holdout gaps across the three datasets. Equal target counts and a common generator support matched comparisons; counting targets alone would not establish identical target positions.

## Files and execution

| Path under `simulation/` | Role |
| --- | --- |
| `joint_experiment.py` | Simulator, splits, state-space models, shared artificial gaps, CNN/residual training and primary experiment |
| `window_models.py` | PPCA and convolutional VAE components |
| `additional_experiments.py` | MLP comparator and null/effect controls |
| `analyze.py` | Participant-level aggregation, paired bootstrap intervals and plots |
| `checks.py` | Gaussian identities, target/future invariance and neural checks |
| `Milestone3.ipynb` | Executed analysis notebook with historical outputs retained and marked |
| `results/replicate_*/` | Synthetic arrays, linear/SSM parameters, six neural checkpoints and training histories per dataset |
| `results/*participant_results.csv`, `results/mlp_gap_results.csv` | Saved participant-level gap and forecast metrics |
| `results/analysis_summary.json` | Archived aggregate results |
| `results/null_effect_checks.json` | Five null and five effect controls; a small diagnostic, not a precise power estimate |
| `report/` | Original Milestone 3 LaTeX and figures; the consolidated final report is in the repository's top-level `paper/` |

The [root README](../README.md) supplies commands for installation, verification and a new run. Training writes to `generated/simulation/` when those commands are followed. The original runner defaults point to the archived `results/` directory, so retain the explicit output argument when running new experiments.

## Independent verification

`scripts/verify_simulation_results.py` uses NumPy and the standard library. It audits saved partitions and scaling, checks row identities and matched target counts, averages optimizer seeds before participant aggregation, and reproduces the hierarchical bootstrap protocol with 10,000 draws and seed 123. It checks 3,744 gap-metric rows, 288 forecast rows, all archived summary fields and 18 paired intervals. It also checks validation-selected residual weights and consistency of null/effect decisions with their saved intervals.

The verifier writes `generated/simulation_validation.json` and `generated/simulation_gap_results_verified.csv`. Its archived validation receipt is in `docs/simulation_result_validation.json`. This verifies saved metrics and their aggregation; it does not refit models or independently reproduce every per-target prediction. Original and current file identities are documented separately in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Findings and limits

The input-driven SSM has primary gap RMSE 0.1682914. The validated residual hybrid has RMSE 0.1682932, giving a hybrid improvement of −0.0000018 with an interval crossing zero. Four of six residual fits select no correction; two select weight 0.25. The nonlinear extension adds no established benefit in this experiment.

The SSM gains 60.18 millinats per observation over its no-input version in one-step predictive density, but its nominal 90% intervals cover 96.36%. This fails the stated 87–93% calibration criterion. The input-driven models receive known covariates that some comparators do not, and the synthetic generator shares structure with the fitted temporal models. Three generated datasets provide limited evidence for generalization to real recordings.
