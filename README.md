# Modeling Partially Observed Pupil Dynamics

**Evaluating Linear, Nonlinear, and Temporal Models of Partially Observed Pupil Dynamics**  
[**Mariya Curry**](https://github.com/ayfaar2009) · [**Kevin J. Wang**](https://github.com/kwang3704) · Rohit Biswas · Raiymbek Kokteubay  
Columbia University — STAT GU4243 — Final Project, December 2026

[Read the final report](paper/final_report.pdf) · [Methods and reproducibility](docs/REPRODUCIBILITY.md) · [Data documentation](docs/DATA.md) · [Team contributions](docs/CONTRIBUTIONS.md)

## Research question

What do nonlinear representations and explicit temporal dynamics each contribute to modeling partially observed pupil time series?

The project distinguishes four tasks: reconstructing observed inputs, recovering concealed intervals, predicting the next observation, and generating new trajectories. These tasks require different evaluation designs. The contribution is a comparison of existing methods with explicit observation masks, training-only scaling, participant-level aggregation, and separate checks of accuracy and temporal fidelity.

## Main findings

The empirical experiment uses 775 quality-controlled StudyForrest movie-viewing windows, each containing 160 positions over 16 seconds. All representation models have four latent dimensions. Lower reconstruction RMSE is better.

| Empirical model | Test participant-macro RMSE |
| --- | ---: |
| Masked rank-four model | 105.481 |
| Probabilistic PCA | **105.103** |
| MLP VAE, seed 17 | 142.601 |
| MLP VAE, seed 29 | 141.611 |
| MLP VAE, seed 43 | 154.055 |
| MLP VAE, mean across seeds | 146.089 |

Scores are in recorded arbitrary pupil units. The observed entries supplied to the encoder are also the scored entries; these are reconstruction scores, not forecasting or gap-recovery scores. Film runs define the partitions, and participants overlap between partitions. The experiment does not establish generalization to a different story.

In the separate simulation reported in Milestone 3, the input-driven state-space model achieved standardized gap RMSE 0.1683, compared with 0.2217 for interpolation and 0.2431 for PPCA. A validation-selected residual VAE added no established improvement. Nominal 90% predictive intervals covered 96.4%, failing the declared calibration criterion. These numbers are in simulation units and are not pooled with empirical scores.

**Availability:** both experiments include source code, data, fitted model parameters, and saved results. The complete Milestone 3 implementation is in [`simulation/`](simulation/README.md), including three synthetic datasets, CNN/MLP/residual-VAE checkpoints, state-space fits, participant-level scores, and an executed notebook. Independent checks reproduce the saved simulation aggregates and bootstrap intervals. Full neural training was not repeated during repository preparation.

## Quick verification

Run from the repository root with Python 3.10 or newer:

```bash
python -m pip install -r requirements-verification.txt
python scripts/check_integrity.py
python scripts/verify_results.py
python scripts/verify_simulation_results.py
python scripts/export_results.py
```

The integrity script verifies file checksums. The empirical verifier recomputes five test scores from saved predictions and source windows, checks masks and split membership, and verifies training-only normalization. The simulation verifier recomputes aggregate scores and bootstrap intervals from saved participant-level records, checks dataset partitions and scaling, and exports the gap-recovery table. New verification outputs go under `generated/`; these commands do not retrain models. Train and validation scores in the empirical export are explicitly identified as archived values.

## Run a new empirical experiment

```bash
python -m pip install -r requirements.txt
python implementation/parity_check.py --out generated/parity.json
python implementation/run_pytorch.py --data data/windows.npz --out generated/empirical_rerun --device cpu
```

The runner fits the masked rank-four and PPCA baselines and all three MLP-VAE seeds. It exports training histories, metrics, predictions, prior samples, configurations, and inference checkpoints. Fixed settings are defined in `prototype/run_reference.py`; the PyTorch implementation is in `implementation/torch_vae.py`.

An interactive version is available in [notebooks/empirical_comparison.ipynb](notebooks/empirical_comparison.ipynb). Open it from this repository; no separately named support archive is needed. The notebook includes a training cell, so running all cells performs a new experiment. Numerical outputs from the submitted experiment remain in `verified_results/`.

## Run a new simulation experiment

From the repository root:

```bash
python -m pip install -r simulation/requirements.txt
cd simulation
python checks.py --out ../generated/simulation_checks.json
python joint_experiment.py --out ../generated/simulation --epochs 160
python additional_experiments.py mlp --out ../generated/simulation
python additional_experiments.py null --out ../generated/simulation
python analyze.py --out ../generated/simulation
```

Run the commands in order: the first experiment produces the data and fits needed by the additional MLP and null/effect analyses. CPU execution is supported. The output argument keeps new runs separate from the submitted `simulation/results/` archive. [Simulation documentation](docs/SIMULATION.md) describes the datasets, artifacts, and validation scope. [Milestone3.ipynb](simulation/Milestone3.ipynb) contains the archived executed analysis; training is controlled separately in that notebook.

## Repository contents

| Path | Contents |
| --- | --- |
| `paper/` | Final PDF, editable LaTeX, bibliography, official NeurIPS style, figure sources and aggregate tables |
| `data/` | Processed windows, validity masks, manifests, preprocessing configuration, QC and source-data license |
| `implementation/` | PyTorch VAE, experiment runner, NumPy/PyTorch parity check |
| `prototype/` | NumPy reference models, mathematical checks, preprocessing and reference outputs |
| `verified_results/` | Archived empirical results, five model parameter exports, three PyTorch checkpoints, histories and diagnostics |
| `notebooks/` | Interactive empirical implementation and evaluation |
| `simulation/` | Milestone 3 source, executed notebook, synthetic datasets, fitted models, histories, participant scores and original milestone source |
| `scripts/` | Integrity verification, independent empirical/simulation result verification and table export |
| `docs/` | Data and reproducibility details, contributions, acknowledgments and validation record |

## Paper and figures

All figures and bibliography entries are included. To redraw the figures:

```bash
python -m pip install -r requirements-figures.txt
python paper/make_figures.py
```

To compile the paper locally:

```bash
cd paper
latexmk -pdf main.tex
```

`tectonic main.tex` is an alternative. The `paper/` folder can also be imported into Overleaf with `main.tex` as the main document. Figure generation uses saved empirical summaries and the simulation table checked against participant-level results; it does not retrain either experiment. The submitted version is `paper/final_report.pdf`; local compilation writes `paper/main.pdf`.

## Reproducibility and scope

The packaged empirical and simulation results are saved executions used in the report. Repository preparation verified data integrity and recomputed reported aggregates, including the simulation's paired bootstrap intervals. Mathematical checks covered the empirical reference implementation and the simulation's Gaussian filtering/smoothing identities, target masking, and synthetic data generation. Full training and raw-source preprocessing were not repeated. PyTorch and Numba were absent from the packaging environment; the archived full simulation checks and framework-parity checks are preserved, and the live checks' narrower scope is documented.

Dependency files specify compatible ranges. Original recorded environments are retained in `verified_results/config.json` and `simulation/environment.json`, with the simulation's original pins in `simulation/requirements-recorded.txt`. Different numerical libraries and hardware can change floating-point results. Model checkpoints support inference and do not contain optimizer state for exact training continuation.

StudyForrest data are supplied under their original [PDDL](data/LICENSE_StudyForrest_PDDL.txt). Source attribution and software notices are in [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md). Assistance used during development and preparation is documented in [docs/AI_USE.md](docs/AI_USE.md).
