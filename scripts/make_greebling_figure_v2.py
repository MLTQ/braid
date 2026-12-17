#!/usr/bin/env python3
"""
Generate polished publication-grade 6-panel Progressive Greebling figure
combining all verified controls (Twin Ceiling, Lexical BoW & Prelude baselines,
Compress-then-Greeble RankMe + Cone Carving, and Test-Time Torus Micro-Greebling).
"""
import json, math, os
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ANALYSIS_DIR = "/run/media/m/Akashic/ML/Braid/analysis"
NPZ_PATH = os.path.join(ANALYSIS_DIR, "toroid_500m_trajectories.npz")
MANIFEST_PATH = os.path.join(ANALYSIS_DIR, "manifest.json")
METRICS_PATH = os.path.join(ANALYSIS_DIR, "greebling_metrics.json")
CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
ARTIFACT_DIR = "/home/m/.gemini/antigravity/brain/58ac4c98-0249-4324-9f82-b8f493b0973b"

ART_SHORT = ["Grammar", "Logic", "Rhetoric", "Arithmetic", "Geometry", "Harmonics", "Cosmology"]
ART_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#fb923c", "#f87171"]
BAND_COLORS = {
    "PC 1–4 (Macro Shape)": "#38bdf8",
    "PC 5–16 (Meso Structure)": "#a78bfa",
    "PC 17–64 (Fine Greebles)": "#fbbf24",
    "PC 65–192 (Micro Detail)": "#f87171",
}


def main():
    data = np.load(NPZ_PATH)
    manifest = json.load(open(MANIFEST_PATH))
    metrics = json.load(open(METRICS_PATH))
    bank = json.load(open(CONCEPTS_PATH))

    concepts = bank["concepts"]
    catalog = manifest["catalog"]
    main_idx = [i for i, e in enumerate(catalog) if not e["is_twin"]]
    steps = metrics["steps"]
    s_k = np.array(steps) / 1000.0
    tiers = np.array([c["tier"] for c in concepts])
    art_idx = np.array([c["art_idx"] for c in concepts])

    nll_n4 = data["nll_n4"][main_idx]
    nll_n1 = data["nll_n1"][main_idx]

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18.5, 11.5), dpi=165, facecolor="#0b0f17")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.33, wspace=0.25, left=0.055, right=0.97, top=0.90, bottom=0.07)

    depth_knots = [(16.0, "N=3"), (27.2, "N=4"), (45.6, "N=6"), (68.0, "Tail")]

    def decorate(ax, title, xlabel, ylabel):
        ax.set_facecolor("#111827")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#f8fafc", pad=8)
        ax.set_xlabel(xlabel, fontsize=9.5, color="#cbd5e1")
        ax.set_ylabel(ylabel, fontsize=9.5, color="#cbd5e1")
        ax.grid(True, alpha=0.14, color="#94a3b8")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#94a3b8", labelsize=8.5)

    def add_knots(ax, y_frac=0.04):
        yl = ax.get_ylim()
        for xk, lbl in depth_knots:
            ax.axvline(xk, color="#64748b", ls="--", lw=0.9, alpha=0.6)
            ax.text(xk + 0.6, yl[0] + y_frac * (yl[1] - yl[0]), lbl, color="#94a3b8", fontsize=7.5, rotation=90, va="bottom")

    # ── Panel A: Cross-Validated Held-Out O(64) Procrustes R^2 + Twin Noise Ceilings ──
    ax1 = fig.add_subplot(gs[0, 0])
    cv = metrics["cv_procrustes_series"]
    twin_ceil = {
        "PC 1–4 (Macro Shape)":     [(26.0, 0.973), (50.0, 0.984)],
        "PC 5–16 (Meso Structure)": [(26.0, 0.921), (50.0, 0.958)],
        "PC 17–64 (Fine Greebles)": [(26.0, 0.754), (50.0, 0.860)],
    }
    for name in ["PC 1–4 (Macro Shape)", "PC 5–16 (Meso Structure)", "PC 17–64 (Fine Greebles)"]:
        col = BAND_COLORS[name]
        ax1.plot(s_k, cv[name], label=name, color=col, lw=2.4)
        xs, ys = zip(*twin_ceil[name])
        ax1.scatter(xs, ys, marker="*", s=110, color=col, edgecolor="#ffffff", linewidth=0.7, zorder=6)
    ax1.scatter([], [], marker="*", s=90, color="#cbd5e1", edgecolor="#ffffff", label="Twin-Fork Ceiling (26k & 50k)")
    ax1.axhline(0.0, color="#64748b", ls=":", lw=1.0, label="Random Null (R² ≤ 0)")
    ax1.set_ylim(-0.22, 1.05)
    decorate(ax1, "A. Spectral Lock-In: Held-Out O(64) Procrustes R²", "Training Step (k)", "Held-Out R² (159 Unseen Concepts)")
    add_knots(ax1, y_frac=0.05)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.72, facecolor="#0f172a")

    # ── Panel B: "Compress Then Greeble" — RankMe Re-Expansion & Prerequisite Carving ──
    ax2 = fig.add_subplot(gs[0, 1])
    edge_c = np.array(metrics["edge_cos_mean"])
    avg_c = np.array(metrics["nonedge_cos_mean"])
    margin = edge_c - avg_c
    ax2.plot(s_k[1:], edge_c[1:], color="#34d399", lw=2.2, label="Direct Prerequisite Cos (489 edges)")
    ax2.plot(s_k[1:], avg_c[1:], color="#f87171", lw=2.2, ls="--", label="All-Pairs Avg Cos (Cone Width)")
    ax2.fill_between(s_k[1:], avg_c[1:], edge_c[1:], color="#34d399", alpha=0.14, label="Prerequisite Margin (+0.18 → +0.35)")
    ax2.set_ylim(0.32, 0.90)
    ax2_r = ax2.twinx()
    rm = np.array(metrics["rankme_n4"])
    ax2_r.plot(s_k[1:], rm[1:], color="#fbbf24", lw=2.1, alpha=0.92, label="RankMe Eff. Dim (right)")
    ax2_r.set_ylim(165, 212)
    ax2_r.set_ylabel("Effective Rank (RankMe)", color="#fbbf24", fontsize=9)
    ax2_r.tick_params(colors="#fbbf24", labelsize=8)
    decorate(ax2, "B. Two-Phase Sculpting: Compress → Re-Expand & Carve", "Training Step (k)", "Latent Cosine Similarity")
    add_knots(ax2, y_frac=0.04)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2, framealpha=0.72, facecolor="#0f172a")

    # ── Panel C: K->22 DAG Geodesic Alignment vs Lexical BoW & Prelude Controls ──
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(s_k, metrics["dag_rho_within_art"], color="#38bdf8", lw=2.4, label="Toroid N=4 Within-Art DAG ρ (0.630)")
    ax3.plot(s_k, metrics["dag_rho_all"], color="#34d399", lw=2.2, label="Toroid N=4 All-Pairs DAG ρ (0.589)")
    ax3.axhline(0.3197, color="#a78bfa", ls="--", lw=1.4, label="Step 71k Prelude 2L Within-Art (0.320)")
    ax3.axhline(0.1650, color="#fb923c", ls=":", lw=1.5, label="Lexical Bag-of-Tokens Control (0.165)")
    ax3.set_ylim(0.02, 0.70)
    decorate(ax3, "C. Human K→22 DAG Alignment vs Lexical Controls", "Training Step (k)", "Spearman ρ (DAG Dist vs Latent Dist)")
    add_knots(ax3, y_frac=0.04)
    ax3.legend(loc="lower right", fontsize=7.6, framealpha=0.72, facecolor="#0f172a")

    # ── Panel D: Developmental Tier Mastery Cascade (Elementary -> College Upper) ──
    ax4 = fig.add_subplot(gs[1, 0])
    tier_spec = [
        ("elementary",    "Elementary (K–5)",    "#38bdf8"),
        ("middle_school", "Middle School (6–8)", "#34d399"),
        ("high_school",   "High School (9–12)",  "#fbbf24"),
        ("college_lower", "College Lower",       "#fb923c"),
        ("college_upper", "College Upper",       "#f43f5e"),
    ]
    for tk, tlbl, tcol in tier_spec:
        m = tiers == tk
        ppls = np.exp(nll_n4[1:, m].mean(axis=1))
        ax4.plot(s_k[1:], ppls, color=tcol, lw=2.2, label=f"{tlbl} (→ {ppls[-1]:.1f})")
    ax4.set_yscale("log")
    ax4.set_ylim(20, 1800)
    decorate(ax4, "D. Developmental Tier Mastery Cascade (N=4 PPL)", "Training Step (k)", "Mean Concept PPL (log scale)")
    add_knots(ax4, y_frac=0.04)
    ax4.legend(loc="upper right", fontsize=7.8, framealpha=0.72, facecolor="#0f172a")

    # ── Panel E: Test-Time Torus Loop Gain (N=1 -> N=4) by Liberal Art @ Step 71k ──
    ax5 = fig.add_subplot(gs[1, 1])
    gains = []
    for a in range(7):
        m = art_idx == a
        p1 = math.exp(float(nll_n1[-1, m].mean()))
        p4 = math.exp(float(nll_n4[-1, m].mean()))
        gains.append(100.0 * (p1 - p4) / p1)
    y_pos = np.arange(7)
    bars = ax5.barh(y_pos, gains, color=ART_COLORS, alpha=0.88, edgecolor="#1e293b")
    ax5.set_yticks(y_pos)
    ax5.set_yticklabels(ART_SHORT, fontsize=9, color="#e2e8f0")
    ax5.invert_yaxis()
    ax5.set_xlim(0, 12.2)
    for b, g in zip(bars, gains):
        ax5.text(g + 0.2, b.get_y() + b.get_height() / 2, f"-{g:.2f}% PPL", va="center", fontsize=8.5, color="#f8fafc", fontweight="bold")
    decorate(ax5, "E. Test-Time Torus Gain (N=1 → N=4) by Liberal Art", "PPL Reduction from 3 Extra Torus Passes (%)", "")

    # ── Panel F: Test-Time Torus Micro-Greebling (Residual Error 1 - CKA on Log Scale) ──
    ax6 = fig.add_subplot(gs[1, 2])
    tt = metrics["test_time_loop"]
    ns = [1, 2, 3, 4, 6]
    for name, col in BAND_COLORS.items():
        res = [max(1e-5, 1.0 - tt[str(n)]["band_cka"][name]) for n in ns]
        ax6.plot(ns, res, marker="o", ms=6, lw=2.3, color=col, label=name)
    ax6.set_yscale("log")
    ax6.set_xticks(ns)
    ax6.set_ylim(5e-5, 4e-2)
    decorate(ax6, "F. Test-Time Torus Micro-Greebling (Step 71k: N=1→6)", "Torus Recurrence Passes (N)", "Band Residual vs N=8 Limit Cycle (1 − CKA, log)")
    ax6.legend(loc="lower left", fontsize=7.6, framealpha=0.72, facecolor="#0f172a")

    fig.suptitle(
        "Braid Toroid-520M Spiral (Step 0 → 71,000 · 74 Checkpoints): Empirical Test of 'Progressive Greebling'",
        fontsize=15, fontweight="bold", color="#f8fafc", y=0.965,
    )
    out_png = os.path.join(ARTIFACT_DIR, "progressive_greebling_analysis.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved polished figure -> {out_png}")


if __name__ == "__main__":
    main()
