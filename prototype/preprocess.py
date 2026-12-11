#!/usr/bin/env python3
"""Reproduce the small StudyForrest pupil-window reference experiment.

The predetermined cohort is all 15 laboratory participants (22--36), runs 1--3.
Run 1 is training, run 2 validation, and run 3 test, across all participants.
This is a separate 45-recording experiment, not the full Milestone 1 audit.

Only the 45 selected gzip members are read from the raw-data ZIP. Their exact
compressed bytes must match the original download manifest's size, MD5, and
SHA-256. Processing is independent for each recording. No interpolation,
normalization, label fitting, or representation-model fitting is performed here.

Example:
    python preprocess.py --archive /path/StudyForrest_Raw_Data.zip \
        --output-dir /path/data
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import platform
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.signal import butter, sosfiltfilt


PARTICIPANTS = tuple(range(22, 37))
SPLITS = {1: "train", 2: "validation", 3: "test"}
FS = 1000
PURGE = 32 * FS
MARGIN = 200
FILTER_EDGE = 500
BIN = 100
WINDOW = 16 * FS
WINDOW_BINS = WINDOW // BIN
THRESHOLDS = {80: 128, 90: 144, 95: 152, 100: 160}
ARCHIVE_PREFIX = "StudyForrest/data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def intervals(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return half-open intervals of true values, including boundary runs."""
    delta = np.diff(np.r_[False, mask, False].astype(np.int8))
    return np.flatnonzero(delta == 1), np.flatnonzero(delta == -1)


def expand_invalid(invalid: np.ndarray, padding: int) -> np.ndarray:
    """Union invalid half-open intervals expanded by padding samples each side."""
    starts, ends = intervals(invalid)
    changes = np.zeros(len(invalid) + 1, dtype=np.int32)
    np.add.at(changes, np.maximum(0, starts - padding), 1)
    np.add.at(changes, np.minimum(len(invalid), ends + padding), -1)
    return np.cumsum(changes[:-1]) > 0


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_algorithm_contract() -> None:
    """Small boundary cases protecting purge/mask semantics, not fit quality."""
    starts, ends = intervals(np.array([True, True, False, True]))
    assert starts.tolist() == [0, 3] and ends.tolist() == [2, 4]
    bad = np.zeros(12, dtype=bool)
    bad[[0, 7]] = True
    expected = np.array([1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0], dtype=bool)
    assert np.array_equal(expand_invalid(bad, 2), expected)
    assert not expand_invalid(np.zeros(12, dtype=bool), 2).any()
    assert expand_invalid(np.ones(12, dtype=bool), 2).all()


def process_recording(values: np.ndarray, participant: int, run: int,
                      sos: np.ndarray) -> tuple[list[np.ndarray], dict, list[dict]]:
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"Expected 4 source columns, got {values.shape}")
    n = len(values)
    if n <= 2 * PURGE + WINDOW:
        raise ValueError(f"Unexpectedly short recording: sub-{participant} run-{run}, N={n}")
    # Include all nonfinite pupil values, as a computational extension of missing.
    raw_invalid = ~np.isfinite(values[:, :3]).all(axis=1) | (values[:, 2] <= 0)
    lo, hi = PURGE, n - PURGE  # half-open bounds in ORIGINAL sample coordinates
    pupil = values[lo:hi, 2]
    invalid = raw_invalid[lo:hi]
    expanded = expand_invalid(invalid, MARGIN)
    starts, ends = intervals(~expanded)
    filtered = np.full(hi - lo, np.nan, dtype=np.float64)
    short_intervals = 0
    short_interval_samples = 0
    processed_intervals = 0
    for begin, end in zip(starts.tolist(), ends.tolist()):
        if end - begin <= 2 * FILTER_EDGE:
            short_intervals += 1
            short_interval_samples += end - begin
            continue
        # A retained interval is >1000 samples, safely longer than SOS padlen.
        smoothed = sosfiltfilt(sos, pupil[begin:end])
        filtered[begin + FILTER_EDGE:end - FILTER_EDGE] = smoothed[FILTER_EDGE:-FILTER_EDGE]
        processed_intervals += 1

    # Bins remain anchored to recording t=0. Partial end bins are discarded.
    first_bin = math.ceil(lo / BIN)
    last_bin_exclusive = hi // BIN
    bin_offset = first_bin * BIN - lo
    bin_count = last_bin_exclusive - first_bin
    pieces = filtered[bin_offset:bin_offset + bin_count * BIN].reshape(bin_count, BIN)
    valid_bins = np.isfinite(pieces).all(axis=1)
    binned = np.full(n // BIN, np.nan, dtype=np.float64)
    target = binned[first_bin:last_bin_exclusive]
    target[valid_bins] = pieces[valid_bins].mean(axis=1)

    # Windows are anchored to t=0 (0,16,32,... s), never restarted at a blink.
    first_window = math.ceil(lo / WINDOW) * WINDOW
    sample_starts = np.arange(first_window, hi - WINDOW + 1, WINDOW, dtype=np.int64)
    kept_windows: list[np.ndarray] = []
    window_rows: list[dict] = []
    threshold_counts = {pct: 0 for pct in THRESHOLDS}
    for start in sample_starts.tolist():
        stop = start + WINDOW
        assert lo <= start and stop <= hi
        assert start % WINDOW == 0 and start % BIN == 0
        x = binned[start // BIN:stop // BIN].copy()
        assert len(x) == WINDOW_BINS
        observed = int(np.isfinite(x).sum())
        for pct, min_count in THRESHOLDS.items():
            threshold_counts[pct] += int(observed >= min_count)
        kept = observed >= THRESHOLDS[80]
        if kept:
            kept_windows.append(x)
        window_rows.append({
            "participant": participant,
            "segment": run,
            "split": SPLITS[run],
            "start_sample": start,
            "end_sample_exclusive": stop,
            "start_s": start / FS,
            "end_s_exclusive": stop / FS,
            "observed_bins": observed,
            "coverage": observed / WINDOW_BINS,
            "retained_at_80_percent": kept,
            "first_movie_frame": float(values[start, 3]),
            "last_movie_frame": float(values[stop - 1, 3]),
        })
    retained_samples = int(np.isfinite(filtered).sum())
    candidate_count = len(sample_starts)
    audit = {
        "participant": participant,
        "segment": run,
        "split": SPLITS[run],
        "native_samples": n,
        "native_duration_s": n / FS,
        "native_invalid_samples": int(raw_invalid.sum()),
        "native_invalid_fraction": float(raw_invalid.mean()),
        "purge_start_samples": PURGE,
        "purge_end_samples": PURGE,
        "retained_start_sample_inclusive": lo,
        "retained_end_sample_exclusive": hi,
        "retained_start_s": lo / FS,
        "retained_end_s_exclusive": hi / FS,
        "samples_after_boundary_purge": hi - lo,
        "invalid_samples_after_purge": int(invalid.sum()),
        "invalid_samples_after_expansion": int(expanded.sum()),
        "extra_invalid_samples_from_200ms_margins": int(expanded.sum() - invalid.sum()),
        "valid_intervals_after_expansion": len(starts),
        "filtered_intervals": processed_intervals,
        "discarded_short_intervals": short_intervals,
        "discarded_short_interval_samples": short_interval_samples,
        "discarded_filter_edge_samples": processed_intervals * 2 * FILTER_EDGE,
        "retained_samples_after_filter_and_edges": retained_samples,
        "full_100ms_bins_inside_purge": bin_count,
        "retained_100ms_bins": int(valid_bins.sum()),
        "partial_bin_samples_discarded": (hi - lo) - bin_count * BIN,
        "native_full_16s_windows": n // WINDOW,
        "boundary_purge_discarded_16s_windows": n // WINDOW - candidate_count,
        "candidate_16s_windows_inside_purge": candidate_count,
        "coverage_discarded_16s_windows_at_80": candidate_count - threshold_counts[80],
        "windows_ge_80_percent": threshold_counts[80],
        "windows_ge_90_percent": threshold_counts[90],
        "windows_ge_95_percent": threshold_counts[95],
        "windows_fully_observed": threshold_counts[100],
        "first_candidate_start_s": float(sample_starts[0] / FS),
        "last_candidate_end_s_exclusive": float((sample_starts[-1] + WINDOW) / FS),
        "first_movie_frame_after_purge": float(values[lo, 3]),
        "last_movie_frame_after_purge": float(values[hi - 1, 3]),
    }
    assert retained_samples == int((~expanded).sum()) - short_interval_samples - processed_intervals * 2 * FILTER_EDGE
    assert threshold_counts[80] >= threshold_counts[90] >= threshold_counts[95] >= threshold_counts[100]
    return kept_windows, audit, window_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validate_algorithm_contract()
    sos = butter(4, 4.0, btype="lowpass", fs=FS, output="sos")
    config = {
        "experiment": "StudyForrest 45-recording reference experiment, separate from full M1 audit",
        "selection": "All participant IDs 22--36 and runs 1--3 selected by identifier before quality inspection",
        "participants": list(PARTICIPANTS),
        "split_by_run": SPLITS,
        "sampling_frequency_hz": FS,
        "native_columns": ["x", "y", "pupil_dil", "movieframe_idx"],
        "pupil_units": "native recorded arbitrary units; no area/diameter/mm conversion",
        "boundary_purge_seconds_each_end": PURGE / FS,
        "purge_rationale": "Conservative exclusion of segment-edge content; exact repeated-video overlap was not independently measured from source movies",
        "purge_order": "Exclude boundaries before artifact masking, filtering, binning, and window selection",
        "bounds": "Half-open sample intervals [32000,N-32000), relative to each recording's original t=0",
        "invalid_rule": "Any nonfinite gaze x/y/pupil, or pupil<=0; movie-frame index is not an artifact criterion",
        "invalid_margin_ms_each_side": MARGIN,
        "filter": "scipy.signal.butter(4,4,fs=1000,output='sos'); sosfiltfilt separately within each valid interval",
        "filter_sos": sos.tolist(),
        "filter_edge_discard_ms_each_side": FILTER_EDGE,
        "short_valid_interval_rule": "Intervals <=1000 samples have no samples remaining after both 500ms edge removals",
        "interpolation": "none",
        "bin_width_samples": BIN,
        "bin_alignment": "Original recording t=0; only full bins wholly inside the purged recording",
        "bin_eligibility": "All 100 filtered native samples must be available",
        "bin_summary": "Arithmetic mean of those 100 samples",
        "window_length_seconds": WINDOW / FS,
        "window_positions": WINDOW_BINS,
        "window_overlap": "none",
        "window_alignment": "Original recording t=0, multiples of 16 seconds, wholly inside purged bounds",
        "selection_min_observed_bins": THRESHOLDS[80],
        "attrition_thresholds_min_bins": THRESHOLDS,
        "normalization": "none; downstream model training must fit transformations only on train",
        "filter_partition_safety": "Each raw recording is processed independently; no filter spans runs or participants",
        "interpretation": "Within-film segment transfer among the same participant cohort, not unseen-story or unseen-person evidence",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "preprocess_script_sha256": sha256_file(Path(__file__)),
    }
    write_json(args.output_dir / "preprocessing_config.json", config)
    all_x: list[np.ndarray] = []
    all_kept_rows: list[dict] = []
    all_window_rows: list[dict] = []
    audits: list[dict] = []
    selected_manifest: list[dict] = []
    with zipfile.ZipFile(args.archive) as archive:
        manifest_bytes = archive.read(f"{ARCHIVE_PREFIX}/metadata/download_manifest.json")
        source_manifest = json.loads(manifest_bytes)
        by_filename = {row["filename"]: row for row in source_manifest}
        metadata_bytes = archive.read(f"{ARCHIVE_PREFIX}/metadata/recording-eyegaze_physio.json")
        metadata = json.loads(metadata_bytes)
        if metadata["SamplingFrequency"] != FS or metadata["Columns"] != config["native_columns"]:
            raise ValueError("Source metadata disagrees with declared sampling/column contract")
        (args.output_dir / "recording-eyegaze_physio.json").write_bytes(metadata_bytes)
        (args.output_dir / "LICENSE_StudyForrest_PDDL.txt").write_bytes(archive.read(f"{ARCHIVE_PREFIX}/metadata/LICENSE"))
        for participant in PARTICIPANTS:
            for run, split in SPLITS.items():
                filename = f"sub-{participant}_task-movie_run-{run}_recording-eyegaze_physio.tsv.gz"
                source_row = by_filename[filename]
                member = f"{ARCHIVE_PREFIX}/raw/{filename}"
                # Buffer one selected compressed recording at a time (roughly 4 MB).
                # Reading to EOF also invokes the ZIP member CRC check.
                with archive.open(member) as stream:
                    blocks = []
                    md5 = hashlib.md5()
                    sha256 = hashlib.sha256()
                    size = 0
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        blocks.append(chunk)
                        size += len(chunk)
                        md5.update(chunk)
                        sha256.update(chunk)
                compressed = b"".join(blocks)
                del blocks
                actual = {"bytes": size, "md5": md5.hexdigest(), "sha256": sha256.hexdigest()}
                for key, value in actual.items():
                    if value != source_row[key]:
                        raise ValueError(f"Integrity mismatch: {filename} {key}")
                with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as stream:
                    table = pd.read_csv(stream, sep="\t", header=None, dtype=np.float64,
                                        na_values=["n/a", "nan", "NaN"], keep_default_na=True)
                values = table.to_numpy(copy=False)
                windows, audit, window_rows = process_recording(values, participant, run, sos)
                all_x.extend(windows)
                kept_rows = [row for row in window_rows if row["retained_at_80_percent"]]
                assert len(windows) == len(kept_rows)
                all_kept_rows.extend(kept_rows)
                all_window_rows.extend(window_rows)
                audit["filename"] = filename
                audits.append(audit)
                selected_manifest.append({**source_row, "archive_member": member,
                                          "verified_bytes": actual["bytes"],
                                          "verified_md5": actual["md5"],
                                          "verified_sha256": actual["sha256"],
                                          "verification": "passed", "participant": participant,
                                          "segment": run, "split": split})
                print(f"{len(audits):02d}/45 sub-{participant} run-{run} {split}: "
                      f"{audit['windows_ge_80_percent']}/{audit['candidate_16s_windows_inside_purge']} windows", flush=True)
                del table, values, compressed

    X = np.stack(all_x)
    mask = np.isfinite(X)
    participant_array = np.array([r["participant"] for r in all_kept_rows], dtype=np.int16)
    segment_array = np.array([r["segment"] for r in all_kept_rows], dtype=np.int8)
    start_array = np.array([r["start_s"] for r in all_kept_rows], dtype=np.float64)
    split_array = np.array([r["split"] for r in all_kept_rows], dtype="U10")
    assert X.ndim == 2 and X.shape[1] == WINDOW_BINS and (mask.sum(axis=1) >= 128).all()
    assert np.isnan(X[~mask]).all() and np.isfinite(X[mask]).all()
    assert len(audits) == 45 and len(selected_manifest) == 45
    assert {r["participant"] for r in audits} == set(PARTICIPANTS)
    for run, split in SPLITS.items():
        assert np.all(split_array[segment_array == run] == split)
    partial_npz = args.output_dir / "windows.partial.npz"
    np.savez_compressed(partial_npz, X=X, mask=mask, participant=participant_array,
                        segment=segment_array, start_s=start_array, split=split_array)
    npz_path = args.output_dir / "windows.npz"
    partial_npz.replace(npz_path)
    write_csv(args.output_dir / "recording_audit.csv", audits)
    write_csv(args.output_dir / "candidate_windows.csv", all_window_rows)
    write_csv(args.output_dir / "window_manifest.csv", all_kept_rows)
    write_json(args.output_dir / "selected_manifest.json", selected_manifest)

    participant_audit = []
    for participant in PARTICIPANTS:
        subset = [r for r in audits if r["participant"] == participant]
        row = {"participant": participant, "recordings": len(subset)}
        for run, split in SPLITS.items():
            record = next(r for r in subset if r["segment"] == run)
            for pct in THRESHOLDS:
                name = "windows_fully_observed" if pct == 100 else f"windows_ge_{pct}_percent"
                row[f"{split}_windows_{pct}"] = record[name]
        row["total_windows_80"] = sum(r["windows_ge_80_percent"] for r in subset)
        participant_audit.append(row)
    write_csv(args.output_dir / "participant_attrition.csv", participant_audit)

    by_split = {}
    for run, split in SPLITS.items():
        subset = [r for r in audits if r["segment"] == run]
        by_split[split] = {"participants_audited": len(subset), "recordings": len(subset),
                           "native_samples": sum(r["native_samples"] for r in subset),
                           "candidate_windows": sum(r["candidate_16s_windows_inside_purge"] for r in subset)}
        for pct in THRESHOLDS:
            name = "windows_fully_observed" if pct == 100 else f"windows_ge_{pct}_percent"
            by_split[split][f"windows_{pct}"] = sum(r[name] for r in subset)
            by_split[split][f"participants_with_windows_{pct}"] = sum(r[name] > 0 for r in subset)

    frame_boundary_observations = []
    for participant in PARTICIPANTS:
        for run_a, run_b in [(1, 2), (2, 3)]:
            a = next(r for r in audits if r["participant"] == participant and r["segment"] == run_a)
            b = next(r for r in audits if r["participant"] == participant and r["segment"] == run_b)
            frame_boundary_observations.append({"participant": participant, "left_run": run_a, "right_run": run_b,
                                                "left_last_frame_after_purge": a["last_movie_frame_after_purge"],
                                                "right_first_frame_after_purge": b["first_movie_frame_after_purge"]})
    native_samples = sum(r["native_samples"] for r in audits)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "archive_name": args.archive.name,
        "selected_recordings": len(audits),
        "all_selected_checksums_match": True,
        "source_download_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "native_samples": native_samples,
        "native_participant_hours": native_samples / FS / 3600,
        "native_invalid_samples": sum(r["native_invalid_samples"] for r in audits),
        "boundary_purged_samples": 2 * PURGE * len(audits),
        "retained_samples_after_filter_and_edges": sum(r["retained_samples_after_filter_and_edges"] for r in audits),
        "full_100ms_bins_inside_purge": sum(r["full_100ms_bins_inside_purge"] for r in audits),
        "retained_100ms_bins": sum(r["retained_100ms_bins"] for r in audits),
        "native_full_16s_windows": sum(r["native_full_16s_windows"] for r in audits),
        "boundary_purge_discarded_16s_windows": sum(r["boundary_purge_discarded_16s_windows"] for r in audits),
        "candidate_16s_windows_inside_purge": sum(r["candidate_16s_windows_inside_purge"] for r in audits),
        "coverage_discarded_windows_at_80": sum(r["coverage_discarded_16s_windows_at_80"] for r in audits),
        "retained_windows": len(X),
        "participants_audited": list(PARTICIPANTS),
        "participants_with_zero_eligible_windows": [r["participant"] for r in participant_audit if r["total_windows_80"] == 0],
        "by_split": by_split,
        "movie_frame_boundary_observations": frame_boundary_observations,
        "movie_frame_index_note": "Movie-frame numbering restarts within each film segment. These recording-local indices cannot independently verify repeated video content across segments. The 32-second purge is a conservative protocol choice, not a measured overlap bound.",
        "windows_npz_sha256": sha256_file(npz_path),
        "validation": "Checksums, sample accounting, purged window bounds, fixed run-to-split map, mask/NaN consistency, and threshold monotonicity passed",
        "interpretive_limit": "Public film data support a computational within-film reference experiment; no psychological or mechanistic identification is established",
    }
    write_json(args.output_dir / "preprocessing_summary.json", summary)
    write_json(args.output_dir / "data_dictionary.json", {
        "X": "N by 160 float64 pupil means in native arbitrary units; unavailable values are NaN",
        "mask": "N by 160 boolean; true iff X position is an observed valid 100-ms mean",
        "participant": "N integer source participant IDs (22--36); zero-window participants stay in attrition CSV",
        "segment": "N integer film run IDs (1,2,3)",
        "start_s": "N float64 window start times relative to original recording t=0 before purge",
        "split": "N unicode strings: train/validation/test mapped exclusively by runs 1/2/3",
        "row_order": "participant ascending, segment ascending, then original window start ascending",
        "not_independent": "Windows within participants/film are dependent; 45 recordings and 15 source participants are not N independent people",
    })
    print(json.dumps({"retained_windows": len(X), "by_split": by_split,
                      "zero_window_participants": summary["participants_with_zero_eligible_windows"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
