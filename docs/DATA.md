# Empirical data

## Contents and units

`data/windows.npz` contains 775 nonoverlapping 16-second pupil windows from StudyForrest movie viewing, sampled after preprocessing at 10 Hz. Each row has 160 positions. Pupil measurements are in the source recording's arbitrary units, not calibrated millimeters.

| Array | Shape | Meaning |
| --- | --- | --- |
| `X` | 775 × 160 | Pupil values; unavailable positions are NaN |
| `mask` | 775 × 160 | Boolean validity mask; true exactly where `X` is finite |
| `participant` | 775 | Source-dataset participant identifier |
| `segment` | 775 | Film run: 1, 2 or 3 |
| `start_s` | 775 | Window start relative to the original recording |
| `split` | 775 | `train`, `validation` or `test` |

The complete field descriptions are in `data/data_dictionary.json`.

## Partitions

| Partition | Film run | Windows | Retained people | Observed positions |
| --- | ---: | ---: | ---: | ---: |
| Training | 1 | 229 | 10 | 32,390 |
| Validation | 2 | 274 | 13 | 39,578 |
| Test | 3 | 272 | 12 | 39,883 |

There are 13 distinct retained people. Ten of the 12 test people also contribute retained training windows. Two lack retained training windows because of quality filtering. This is a film-segment split, not a deliberately constructed unseen-person or unseen-story test. Windows from the same person and film are dependent.

## Preprocessing

The implemented subset comprises 45 recordings: source participants 22–36 and film runs 1–3. The broader initial audit covered all eight runs. Each recording is trimmed by 32 seconds at both ends. Invalid pupil/gaze samples are masked and padded by 200 ms. Valid segments are filtered using a fourth-order 4 Hz forward-backward Butterworth filter with 500 ms edge exclusions. A 100 ms bin is retained only when all its native samples are valid. Windows require at least 80% coverage. No interpolation supplies missing observations to the model.

The exact configuration and QC accounting are supplied in `data/preprocessing_config.json`, `data/preprocessing_summary.json`, and the manifest/attrition CSV files. Preprocessing is acausal; it does not support online forecasting claims.

Normalization uses only observed training entries: mean 1495.9576946263116 and standard deviation 555.3049773295453. The same values apply to validation and test. Missing standardized entries are zero-filled for storage and supplied alongside their mask; they are not observed zero-valued responses.

## Public raw data

The repository includes the verified processed arrays, not the large raw recordings. `data/selected_manifest.json` lists the 45 original URLs, compressed sizes, MD5 and SHA-256 hashes.

`prototype/preprocess.py` accepts a ZIP containing the raw compressed recordings under `StudyForrest/data/raw/`, plus `StudyForrest/data/metadata/download_manifest.json`, `recording-eyegaze_physio.json`, and `LICENSE`. The selected manifest, metadata JSON and license are included here as the corresponding metadata sources.

```bash
python prototype/preprocess.py --archive StudyForrest_Raw_Data.zip --output-dir generated/rebuilt_data
```

This command requires the separately obtained raw-source ZIP. Source download and full preprocessing were not rerun during repository preparation.
