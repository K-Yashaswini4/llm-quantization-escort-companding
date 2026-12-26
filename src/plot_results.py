"""Generate diagnostic and result figures for escort companding quantization."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from .quantizers import gamma_tag


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def plot_distribution_and_codebooks(
    global_samples: np.ndarray,
    codebooks: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, float | None]],
    out_path: Path,
) -> None:
    """Figure 1: Empirical normalized weight distribution vs Gaussian + 3-bit codebook placements."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    ax = axes[0]
    edges = np.linspace(-1.0, 1.0, 201)
    hist, _ = np.histogram(np.clip(global_samples, -1.0, 1.0), bins=edges, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    gauss_sigma = float(np.std(global_samples))
    ax.plot(centers, np.maximum(hist, 1e-4), color="#1F2937", linewidth=1.8, label="Empirical (group-128 norm.)")
    ax.plot(
        centers,
        np.maximum(norm.pdf(centers, 0.0, gauss_sigma), 1e-4),
        color="#C44E52",
        linestyle="--",
        linewidth=1.5,
        label=rf"Gaussian $\mathcal{{N}}(0, {gauss_sigma:.2f}^2)$",
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"Normalized Weight $w / s_g$")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("Weight Distribution: Sharp Peak, Heavy Tails")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    show_gammas = [
        (0.0, r"Uniform ($\gamma=0$)"),
        (0.1, r"Paper ($\gamma=0.1$)"),
        (1.0 / 3.0, r"Panter–Dite ($\gamma=1/3$)"),
        (1.0, r"Quantile ($\gamma=1$)"),
    ]
    palette = ["#C44E52", "#DD8452", "#55A868", "#4C72B0"]
    for y_idx, ((g_val, _), col) in enumerate(zip(show_gammas, palette)):
        cb_p, bd_p, _ = codebooks[(f"escort_{gamma_tag(g_val)}", 3)]
        ax.hlines(y_idx, -1.0, 1.0, color="#E5E7EB", linewidth=2.0, zorder=1)
        for b_pt in bd_p:
            ax.vlines(b_pt, y_idx - 0.16, y_idx + 0.16, color=col, alpha=0.65, linewidth=1.0, zorder=2)
        ax.scatter(cb_p, np.full_like(cb_p, y_idx), color=col, s=38, zorder=3)
    ax.set_yticks(range(len(show_gammas)))
    ax.set_yticklabels([lbl for _, lbl in show_gammas], fontsize=9)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel(r"Allowed Value (in $[-1, 1]$)")
    ax.set_title("3-Bit Codebook: Same 8 Slots, Different Placement")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_results_vs_gamma(
    results_df: pd.DataFrame,
    bits_list: List[int],
    out_path: Path,
) -> None:
    """Figure 2: Weight SQNR, WikiText-2 perplexity (log scale), and ARC-Challenge acc_norm vs gamma."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    fp16_row = results_df[results_df["bits"] == 16].iloc[0]
    bit_colors = {3: "#4C72B0", 4: "#55A868"}
    bit_markers = {3: "o", 4: "^"}

    # Panel A: SQNR vs gamma
    ax = axes[0]
    for b in bits_list:
        sub = results_df[(results_df["bits"] == b) & (results_df["method"].str.startswith("escort_"))].sort_values("gamma")
        ax.plot(sub["gamma"], sub["sqnr_db"], marker=bit_markers[b], color=bit_colors[b], linewidth=2.0, label=f"{b}-bit Escort")
        lm_r = results_df[(results_df["bits"] == b) & (results_df["method"] == "lloyd_max")]
        nf_r = results_df[(results_df["bits"] == b) & (results_df["method"] == "nf")]
        if not lm_r.empty:
            ax.axhline(
                lm_r["sqnr_db"].iloc[0],
                color=bit_colors[b],
                linestyle=":",
                alpha=0.75,
                linewidth=1.2,
                label=f"{b}-bit Lloyd-Max ({lm_r['sqnr_db'].iloc[0]:.2f} dB)",
            )
        if not nf_r.empty:
            ax.scatter(
                [0.97],
                [nf_r["sqnr_db"].iloc[0]],
                color=bit_colors[b],
                marker="D",
                s=45,
                zorder=5,
                label=f"{b}-bit NF ({nf_r['sqnr_db'].iloc[0]:.2f} dB)",
            )
    ax.axvline(1.0 / 3.0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.7, label=r"Panter–Dite ($1/3$)")
    ax.set_xlabel(r"Escort Exponent $\gamma$")
    ax.set_ylabel("Weight SQNR (dB, higher = better)")
    ax.set_title(r"Weight SQNR vs. $\gamma$")
    ax.legend(frameon=False, fontsize=7.5)

    # Panel B: WikiText-2 PPL vs gamma (log scale)
    ax = axes[1]
    ax.axhline(fp16_row["ppl"], color="black", linestyle="--", linewidth=1.3, label=f"FP16 ({fp16_row['ppl']:.2f})")
    for b in bits_list:
        sub = results_df[(results_df["bits"] == b) & (results_df["method"].str.startswith("escort_"))].sort_values("gamma")
        ax.plot(sub["gamma"], sub["ppl"], marker=bit_markers[b], color=bit_colors[b], linewidth=2.0, label=f"{b}-bit Escort")
        lm_r = results_df[(results_df["bits"] == b) & (results_df["method"] == "lloyd_max")]
        nf_r = results_df[(results_df["bits"] == b) & (results_df["method"] == "nf")]
        if not lm_r.empty:
            ax.axhline(
                lm_r["ppl"].iloc[0],
                color=bit_colors[b],
                linestyle=":",
                alpha=0.75,
                linewidth=1.2,
                label=f"{b}-bit Lloyd-Max",
            )
        if not nf_r.empty:
            ax.scatter(
                [0.97],
                [nf_r["ppl"].iloc[0]],
                color=bit_colors[b],
                marker="D",
                s=45,
                zorder=5,
                label=f"{b}-bit NF",
            )
    ax.axvline(1.0 / 3.0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlabel(r"Escort Exponent $\gamma$")
    ax.set_ylabel("WikiText-2 PPL (log scale, lower = better)")
    ax.set_title(r"WikiText-2 Perplexity vs. $\gamma$")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    # Panel C: ARC-Challenge acc_norm vs gamma
    ax = axes[2]
    ax.axhline(
        fp16_row["arc_acc_norm"] * 100,
        color="black",
        linestyle="--",
        linewidth=1.3,
        label=f"FP16 ({fp16_row['arc_acc_norm'] * 100:.1f}%)",
    )
    for b in bits_list:
        sub = results_df[(results_df["bits"] == b) & (results_df["method"].str.startswith("escort_"))].sort_values("gamma")
        ax.plot(
            sub["gamma"],
            sub["arc_acc_norm"] * 100,
            marker=bit_markers[b],
            color=bit_colors[b],
            linewidth=2.0,
            label=f"{b}-bit Escort",
        )
    ax.axvline(1.0 / 3.0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel(r"Escort Exponent $\gamma$")
    ax.set_ylabel("ARC-Challenge acc_norm (%)")
    arc_n = int(fp16_row["arc_n"]) if "arc_n" in results_df.columns and pd.notna(fp16_row["arc_n"]) else 1172
    ax.set_title(f"ARC-Challenge Zero-Shot (n={arc_n})")
    ax.legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-plot Figure 2 from a saved results CSV.")
    parser.add_argument("--results-csv", type=Path, default=Path("results/summary_simple.csv"))
    parser.add_argument("--out-path", type=Path, default=Path("results/plots/02_results_vs_gamma.png"))
    args = parser.parse_args()

    df = pd.read_csv(args.results_csv)
    if "arc_acc_norm" not in df.columns and "arc_acc_norm_pct" in df.columns:
        df["arc_acc_norm"] = df["arc_acc_norm_pct"] / 100.0
    if "sqnr_db" in df.columns:
        df["sqnr_db"] = pd.to_numeric(df["sqnr_db"], errors="coerce")
    bits_list = sorted(int(b) for b in df["bits"].unique() if int(b) != 16)
    plot_results_vs_gamma(df, bits_list, args.out_path)
    print(f"Saved {args.out_path.resolve()}")


if __name__ == "__main__":
    main()
