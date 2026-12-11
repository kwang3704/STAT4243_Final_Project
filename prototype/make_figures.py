#!/usr/bin/env python3
"""Plot saved reference-experiment results without fitting or changing models.

Run from any directory: python make_figures.py
Outputs are written to generated/reference_figures/ at the repository root.
The VAE illustrated in reconstruction panels is the fixed seed 17, never the
best-performing seed selected from test results. Window selection is descriptive
and explicitly recorded in figure_manifest.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
DATA = BASE.parent / "data"
OUT = BASE.parent / "generated" / "reference_figures"
TEAL = "#167D8D"
ORANGE = "#BC642B"
INK = "#202B33"
MUTED = "#5C6770"
GRID = "#DDE2E6"
GAP = "#E5E8EB"
SEED = 17


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_axis(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#AEB7BE")
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, length=3, width=0.6)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, filename: str) -> Path:
    path = OUT / filename
    fig.savefig(path, dpi=300, facecolor="white", edgecolor="none")
    plt.close(fig)
    return path


def masked_rmse(x: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.sqrt(np.where(mask, (prediction - x) ** 2, 0.0).sum(axis=1) / mask.sum(axis=1))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK,
        "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "savefig.dpi": 300, "figure.dpi": 120,
    })
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    with (RESULTS / "heldout_perparticipant_rmse.csv").open() as stream:
        person_rows = list(csv.DictReader(stream))
    results = np.load(RESULTS / "test_reconstructions_and_latents.npz", allow_pickle=False)
    source = np.load(DATA / "windows.npz", allow_pickle=False)
    test_indices = results["test_indices"]
    assert np.all(source["split"][test_indices] == "test")
    assert np.all(results["segment_test"] == 3)
    np.testing.assert_array_equal(source["mask"][test_indices], results["mask_test"])
    np.testing.assert_allclose(source["X"][test_indices], results["X_test_raw"], equal_nan=True)
    assert len(test_indices) == 272

    model_rows = [
        ("masked_rank4", "deterministic", "masked_rank4", "Masked rank-4", "#5D717C"),
        ("ppca", "deterministic", "ppca", "PPCA", TEAL),
        ("vae_mlp", "17", "vae_mlp_seed17", "MLP VAE · seed 17", ORANGE),
        ("vae_mlp", "29", "vae_mlp_seed29", "MLP VAE · seed 29", ORANGE),
        ("vae_mlp", "43", "vae_mlp_seed43", "MLP VAE · seed 43", ORANGE),
    ]
    manifest = {
        "purpose": "Scientific figures for the fixed-budget 45-recording reference experiment",
        "source_hashes": {
            name: sha256(RESULTS / name) for name in
            ("metrics.json", "heldout_perparticipant_rmse.csv", "test_reconstructions_and_latents.npz")
        },
        "windows_npz_sha256": sha256(DATA / "windows.npz"),
        "model_changes_or_fits": "none",
        "units": "native recorded arbitrary pupil units; no millimeter, area, or diameter conversion",
        "scoring": "RMSE only at observed input positions; retrospective/acausal reconstruction",
        "split": "run 3 test; same one-film benchmark",
        "n_test_windows": 272,
        "n_test_participants": 12,
        "figure_1": {},
        "figure_2": {},
    }

    # Figure 1. Descriptive participant scatter plus unweighted participant mean.
    fig, ax = plt.subplots(figsize=(6.5, 4.15))
    fig.subplots_adjust(left=0.255, right=0.88, top=0.80, bottom=0.29)
    fig.text(0.06, 0.952, "Test reconstruction error", fontsize=13, weight="bold")
    fig.text(0.06, 0.892, "Run 3 · 272 windows · 12 participants · four latent dimensions", fontsize=9, color=MUTED)
    model_stats = []
    for y, (name, seed, key, label, color) in enumerate(model_rows):
        selected = sorted(
            (r for r in person_rows if r["model"] == name and r["seed"] == seed),
            key=lambda r: int(r["participant"]),
        )
        assert len(selected) == 12 and all(r["split"] == "test" for r in selected)
        values = np.array([float(r["rmse_raw_pupil_units"]) for r in selected])
        macro = float(metrics[key]["splits"]["test"]["participant_macro_rmse_raw_pupil_units"])
        np.testing.assert_allclose(values.mean(), macro, rtol=1e-12)
        # Fixed offsets show individual values; they are not error bars or CIs.
        offsets = np.linspace(-0.115, 0.115, len(selected))
        ax.scatter(values, y + offsets, s=15, color="#A9B3BB", edgecolors="white", linewidths=0.35, alpha=0.9, zorder=2)
        ax.scatter([macro], [y], marker="D", s=52, color=color, edgecolors="white", linewidths=0.8, zorder=4)
        ax.text(1.025, y, f"{macro:.1f}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", weight="bold", color=color, fontsize=9.5)
        model_stats.append({"model": key, "participant_macro_rmse_raw": macro,
                            "participant_ids": [int(r["participant"]) for r in selected],
                            "individual_rmse_raw": values.tolist()})
    ax.set_yticks(range(len(model_rows)), [r[3] for r in model_rows])
    ax.set_ylim(4.55, -0.55)
    ax.set_xlim(0, 255)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.tick_params(axis="y", length=0, pad=9)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.65)
    ax.set_xlabel("RMSE (arbitrary pupil units; lower is better)", labelpad=8)
    ax.text(1.025, 1.045, "Mean", transform=ax.transAxes, fontsize=8.5, color=MUTED)
    clean_axis(ax)
    ax.spines["left"].set_visible(False)
    fig.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color="#A9B3BB", markersize=4, label="Participant RMSE"),
        Line2D([], [], marker="D", linestyle="none", color=INK, markersize=5, label="Equal-participant mean"),
    ], loc="lower center", bbox_to_anchor=(0.53, 0.112), ncol=2, frameon=False, fontsize=8.2, handletextpad=0.5, columnspacing=1.4)
    fig.text(0.06, 0.073, "Observed positions only. All three VAE seeds are shown; no confidence intervals are plotted.", fontsize=7.7, color=MUTED)
    fig.text(0.06, 0.035, "Fixed budget: PPCA 150 EM iterations; each VAE 120 epochs. Acausal reconstruction.", fontsize=7.7, color=MUTED)
    fig1 = save(fig, "01_test_reconstruction_rmse.png")
    manifest["figure_1"] = {"file": fig1.name, "model_statistics": model_stats,
                              "uncertainty": "No confidence intervals computed or implied; circles are individual participant values"}

    # Figure 2. Explicit descriptive selection; seed 17 fixed independently of results.
    x = results["X_test_raw"]
    mask = results["mask_test"]
    ppca = results["reconstruction_ppca_raw"]
    vae = results[f"reconstruction_vae_mlp_seed{SEED}_raw"]
    p_error = masked_rmse(x, ppca, mask)
    v_error = masked_rmse(x, vae, mask)
    order = np.argsort(p_error, kind="stable")
    median_index = int(order[(len(order) - 1) // 2])
    assert np.all(p_error > 0)
    ratio = v_error / p_error
    worst_index = int(np.argmax(ratio))
    selected_indices = [median_index, worst_index]
    titles = ["Central PPCA-error window", "Diagnostic extreme: largest VAE / PPCA error ratio"]
    time = (np.arange(160) + 0.5) / 10  # 100-ms bin centers, 0.05--15.95 s
    all_visible = np.concatenate([x[selected_indices].ravel(), ppca[selected_indices].ravel(), vae[selected_indices].ravel()])
    y_min, y_max = np.nanmin(all_visible), np.nanmax(all_visible)
    y_pad = 0.09 * (y_max - y_min)
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.735, bottom=0.19, hspace=0.76)
    fig.text(0.06, 0.958, "Two held-out reconstruction windows", fontsize=13, weight="bold")
    fig.text(0.06, 0.917, "Run 3 · 16 seconds at 10 Hz · PPCA and fixed VAE seed 17", fontsize=9, color=MUTED)
    fig.legend(handles=[
        Line2D([], [], color=INK, linewidth=1.5, label="Observed"),
        Line2D([], [], color=TEAL, linewidth=1.5, label="PPCA"),
        Line2D([], [], color=ORANGE, linewidth=1.5, linestyle="--", label="MLP VAE · seed 17"),
        Patch(facecolor=GAP, edgecolor="none", label="Unobserved / unscored"),
    ], loc="upper center", bbox_to_anchor=(0.52, 0.879), ncol=4, frameon=False,
       fontsize=8.0, handlelength=1.6, handletextpad=0.5, columnspacing=0.9)
    selection_rows = []
    for ax, index, title in zip(axes, selected_indices, titles):
        unavailable = ~mask[index]
        change = np.diff(np.r_[False, unavailable, False].astype(np.int8))
        for begin, end in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1)):
            ax.axvspan(begin / 10, end / 10, color=GAP, linewidth=0, zorder=0)
        ax.plot(time, ppca[index], color=TEAL, linewidth=1.5, zorder=2)
        ax.plot(time, vae[index], color=ORANGE, linewidth=1.4, linestyle="--", zorder=2)
        ax.plot(time, x[index], color=INK, linewidth=1.35, zorder=3)
        participant = int(results["participant_test"][index])
        start = float(results["start_s_test"][index])
        coverage = float(mask[index].mean())
        ax.set_title(f"{title}\nParticipant {participant} · starts at {start:.0f} s · observed {coverage:.0%}\n"
                     f"Masked RMSE: PPCA {p_error[index]:.1f}  |  VAE {v_error[index]:.1f}",
                     loc="left", fontsize=8.7, pad=7)
        ax.set_xlim(0, 16)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", color=GRID, linewidth=0.55)
        ax.set_ylabel("Pupil (arbitrary units)", fontsize=8.3)
        clean_axis(ax)
        selection_rows.append({
            "test_row_index": index, "original_windows_npz_row": int(test_indices[index]),
            "selection": title, "participant": participant, "segment": 3,
            "start_s_original_recording": start, "observed_fraction": coverage,
            "ppca_window_masked_rmse_raw": float(p_error[index]),
            "vae_seed17_window_masked_rmse_raw": float(v_error[index]),
            "vae_to_ppca_rmse_ratio": float(ratio[index]),
        })
    axes[-1].set_xlabel("Time within window (seconds)", labelpad=7)
    fig.text(0.06, 0.075, "Whole-window information is used for acausal reconstruction. Gray intervals are unscored.", fontsize=7.7, color=MUTED)
    fig.text(0.06, 0.038, "Descriptive selection: central PPCA error and a relative-error extreme; shared vertical scale.", fontsize=7.7, color=MUTED)
    fig2 = save(fig, "02_heldout_reconstruction_windows.png")
    manifest["figure_2"] = {
        "file": fig2.name,
        "illustrated_vae_seed": SEED,
        "vae_selection_rule": "Use fixed predeclared seed 17, not the seed with smallest test error",
        "central_window_rule": "Stable-sort all 272 test-window PPCA masked RMSEs; choose zero-based rank 135, the lower central rank for even N",
        "extreme_window_rule": "Choose first test row maximizing VAE-seed17 RMSE / PPCA RMSE; every PPCA RMSE is positive",
        "windows": selection_rows,
        "time_coordinates": "100-ms bin centers 0.05,0.15,...,15.95 seconds; plot limits 0--16 seconds",
        "missingness": "Observed trace retains NaN gaps. Gray shading denotes unobserved/unscored bins. Model curves there are unvalidated reconstruction outputs.",
        "caution": "The second window deliberately illustrates a relative-error extreme and is not a typical-performance estimate. Neither reconstruction plot validates physiology or psychology.",
    }
    manifest["output_hashes"] = {p.name: sha256(p) for p in [fig1, fig2]}
    manifest["plot_script_sha256"] = sha256(Path(__file__))
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT / "figure_captions.txt").write_text(
        "Figure 1. Held-out reconstruction error in the fixed-budget reference experiment. "
        "All 272 eligible run-3 windows from 12 contributing participants were evaluated at their "
        "observed positions. Small circles show participant-level RMSE; diamonds and numbers show "
        "the unweighted mean across those 12 participants. Native pupil units remain arbitrary. "
        "All three fixed VAE seeds are shown; no confidence intervals are plotted. PPCA reached "
        "its 150-iteration cap and all VAEs reached their 120-epoch cap, so this figure describes "
        "these fits rather than an optimized comparison of model families.\n\n"
        "Figure 2. Saved PPCA and fixed-seed-17 MLP-VAE reconstructions of two held-out windows. "
        "The upper panel is the lower central test window after ranking by PPCA masked RMSE. "
        "The lower panel maximizes the ratio of VAE-seed17 to PPCA masked RMSE and is explicitly "
        "a diagnostic extreme. Observed traces retain missing gaps; gray bands mark unobserved "
        "positions, which are excluded from scoring. Reconstruction curves use information "
        "from the whole window and share a common vertical scale. These retrospective examples "
        "do not establish forecasting, gap-imputation accuracy, or psychological interpretation.\n"
    )
    print(json.dumps({"figures": [str(fig1), str(fig2)], "selected_windows": selection_rows}, indent=2))


if __name__ == "__main__":
    main()
