# Reproducibility

## Available evidence

| Component | Available materials | Verification or limitation |
| --- | --- | --- |
| Empirical dataset | Processed arrays, masks, source manifests, QC, preprocessing code | Dataset checksum, split membership, mask consistency and training scaling verified |
| Linear and MLP models | NumPy and PyTorch source, saved parameters, histories, predictions | Saved model parameters reproduce archived predictions through the NumPy reference |
| Empirical reported metrics | Aggregate and per-participant tables, source windows and predictions | Five test scores and 60 participant rows independently recomputed |
| Framework parity | Executable parity script and archived parity outputs | Archived checks retained; PyTorch not present in the packaging environment, so framework parity was not rerun there |
| Simulation | Complete implementation, three synthetic datasets and split/scaling records, fitted models, checkpoints, histories and participant-level scores | Original 89-file manifest verified; saved aggregate scores and 18 bootstrap intervals independently recomputed; full training not repeated |
| Simulation mathematics | Original check suite and saved output; live NumPy/SciPy checks | Dense-Gaussian filtering/smoothing, masking, gap rules and seed-17 data regeneration checked; neural checks not rerun |
| Final Colab verification | Executed notebook, receipt, command record, verification outputs and environment record in `execution/colab_2026-12-11/` | Saved empirical and simulation verification passed December 11, 2026; no empirical or simulation retraining |
| Final paper | PDF, LaTeX, bibliography, vector figures, plotting script | Typesetting and reported values checked; report compilation does not execute experiments |

## Numerical contract

The empirical primary score pools squared errors over observed samples within each participant, takes that participant's RMSE, and averages participant RMSEs equally. The scored test values are also available during latent inference. No artificial concealment is used in this empirical reconstruction metric.

All representation models have four latent dimensions. The VAE uses a 32-unit tanh hidden layer, a four-dimensional diagonal Gaussian posterior, and an isotropic observation variance. The encoder concatenates 160 standardized values with the 160-position validity mask. Training uses the Gaussian observed-data negative log likelihood plus one latent KL term per window, Adam, and fixed seeds 17, 29 and 43. Validation participant-macro RMSE selects the checkpoint; test scores do not select seeds or hyperparameters.

PPCA reaches its 150-iteration budget without satisfying its declared convergence tolerance. All VAE fits reach the 120-epoch cap and select epoch 119 in one-based numbering. The results are fixed-budget comparisons rather than proofs of optimal attainable performance.

Prior samples include observation noise and are separate from noise-free decoder means. Their temporal mismatch must not be hidden by displaying only the decoder mean. The observed signal was filtered, whereas model observation noise is temporally independent; this contributes to the interpretation of generation diagnostics.

## Running and verification

The main README contains executable commands. `scripts/verify_results.py` performs empirical data and score checks without PyTorch or model training. `scripts/verify_simulation_results.py` independently recomputes the simulation's aggregate gap scores, predictive-density summaries, hierarchical bootstrap intervals and generation-summary aggregates, validates the saved dataset partitions and training scaling, and exports the report-facing gap table. It verifies aggregation from saved scores rather than generating fresh predictions from every checkpoint. `scripts/export_results.py` writes an empirical CSV with explicitly labeled archived train/validation scores and recomputed test scores. `scripts/check_integrity.py` checks the distributed files against `CHECKSUMS.sha256` and does not access the network.

New outputs belong under `generated/`, which is excluded from version control. The archived `verified_results/` and `simulation/results/` folders should remain unchanged. A changed data file, preprocessing pipeline, architecture, objective or fitting budget defines a new experiment and must not be labeled as the archived run.

## Environment

The original empirical execution metadata record Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3 and PyTorch 2.14.1+cpu, using CPU and float64. These values are retained as run metadata, not asserted to be available on every package index. The repository dependency files specify compatible version ranges rather than an exact reconstruction of that environment.

The simulation records Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, PyTorch 2.15.0+cpu and Numba 0.68.1 in `simulation/environment.json`. Its original pins are retained in `simulation/requirements-recorded.txt`; the execution requirements use ranges. These metadata are records of the supplied execution, not a guarantee that every exact version is obtainable from a package index.

The earlier repository-packaging verification used Python 3.12 with NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. PyTorch and Numba were absent in that environment. This historical limitation does not describe the later Colab session. No full training rerun is claimed. Inference checkpoint files do not include optimizer state and cannot reproduce the exact point of training continuation.

## Final Colab execution and package provenance

Raiymbek's Google Colab run completed on December 11, 2026, from 14:06:54 to 14:08:30 UTC. Its receipt records successful integrity checks before and after verification, empirical score verification, simulation aggregate/bootstrap verification, and empirical table export. All six recorded commands returned zero. Empirical and simulation retraining were both disabled and neither completed; the report continues to use the archived experiment results.

The receipt records Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, Matplotlib 3.10.0, PyTorch 2.14.1+cpu, and Numba 0.64.0 for that session. Installed frameworks alone do not establish that training or framework-parity checks were executed. The [receipt](../execution/colab_2026-12-11/execution_receipt.json), [command record](../execution/colab_2026-12-11/command_log.json), and [executed notebook](../notebooks/Pupil_Dynamics_Final_Project.ipynb) delimit the verification scope.

The frozen notebook verifies the original support archive SHA-256 `3df06f7ffe5e60502f56989b8188c33c4d011bbfa3e2bd01d796e346736d6299` and historical report SHA-256 `e5f93f96e45f5d3541ba85a6c7b286953077e36e05c93078857c5edaf85bbc3f`. These identify the package used in that Colab session, not the later final report and documentation updates. The original receipt and executed notebook are retained unchanged. The current distribution has its own root checksum manifest; use the README's quick-verification commands for the current checkout. The separate `empirical_comparison.ipynb` remains available for a new empirical fitting run.

## Packaging changes

The two command-line defaults now resolve the sibling `prototype/` directory. The reference plotting script writes into `generated/reference_figures/`. The empirical notebook's loading cells now locate this repository rather than a separately named historical support ZIP. Model and training definitions are retained; explanatory presentation advice is removed. Empirical notebook outputs and execution counts are cleared so that historical results are not mistaken for execution of the adapted notebook.

Non-sensitive historical session path keys in `protected_numpy_files_verification.json` are normalized to repository-relative paths. Assistance metadata is factual rather than instructional. Original source-code hash fields in saved execution metadata remain historical values. Current distributed bytes are recorded by the root checksum manifest.

All included numerical `.npz` data/parameter arrays and `.pt` checkpoints are copied without numerical alteration. The NumPy reference result subset retains the configuration, aggregate metrics, participant scores and test arrays used by the runner and comparison; redundant prototype figures and extra reference outputs are omitted. The complete report-facing PyTorch output set remains in `verified_results/`.

The supplied Milestone 3 source is integrated under `simulation/`. Dependency ranges, notebook startup paths and the output path for `checks.py` were adapted. The notebook retains its archived outputs and labels them as such. All 72 files within `simulation/results/` remain byte-identical to the supplied archive. Session logs were omitted. `simulation/SHA256.original.json` preserves the original archive manifest, including filenames before packaging; use the root manifest to check the current distribution. `docs/simulation_archive_validation.json` records the original manifest audit, and `docs/simulation_math_validation.json` records the live mathematical checks. The latter extracted original NumPy/SciPy definitions and disabled only Numba decorators in memory; it did not execute neural components.

## Simulation scope

`paper/data/simulation_gap_results.csv` contains full-precision aggregates recomputed from the supplied participant-level results. The same table is exported under `generated/` by the independent verifier. The source CSVs in `simulation/results/` support regeneration of the reported bootstrap intervals; the fitted models and simulation source support new experiments. The state-space model has known input covariates not supplied to every comparator; this limits causal attribution of its advantage. The calibration failure and absence of established benefit from the residual VAE are retained.

The NumPy rank-four synthetic diagnostic in `prototype/verify_reference.py` checks implementation behavior. It is a different experiment from the complete Milestone 3 temporal simulation now provided under `simulation/`.
