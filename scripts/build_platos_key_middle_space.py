#!/usr/bin/env python3
"""
Step 3 of External Platonic Middle-Space Study (Plato's Key + PRH 2405.07987):
Map Braid Toroid-520M's mid-layer Toroid Core (Step 0 -> 71,000) into the
COMPLETELY EXTERNAL 3-Family Platonic Consensus Middle-Space (LFM3-1.7B + RoBERTa-Large + BGE)
via closed-form Plato's Key transition maps:
    z_hat = mu_Plato + s_t * R_t * (z_Braid(t) - mu_t)

Zero self-reference, zero initial-condition idiosyncrasy!
Produces:
  1. Strict 50/50 held-out External Spectral Band Lock-In (Alien PC 1-4 vs 5-16 vs 17-64)
  2. PRH Mutual k-NN (k=15, k=35) & CKA vs each alien family + Consensus (Core vs Post-Coda!)
  3. Publication PNG (`platos_key_external_greebling.png`)
  4. Interactive 3D Ghost-vs-Solid Studio (`platos_key_middle_space.html`):
     Frozen Alien Platonic Target Wireframe vs Braid's Plato's-Key-Mapped Solid Concave Hull,
     colored live by PRH Mutual k-NN agreement (Emerald=Matched, Coral=Idiosyncratic, Cyan=Unreached)!
"""
import json, math, os, time
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import ConvexHull

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ANALYSIS_DIR = "/run/media/m/Akashic/ML/Braid/analysis"
PK_DIR = os.path.join(ANALYSIS_DIR, "platos_key")
EXT_NPZ = os.path.join(PK_DIR, "external_platonic_consensus.npz")
CORE_NPZ = os.path.join(PK_DIR, "braid_500m_midlayer_core.npz")
MAIN_NPZ = os.path.join(ANALYSIS_DIR, "toroid_500m_trajectories.npz")
MAIN_MAN = os.path.join(ANALYSIS_DIR, "manifest.json")
CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
ARTIFACT_DIR = "/home/m/.gemini/antigravity/brain/58ac4c98-0249-4324-9f82-b8f493b0973b"

ART_SHORT = ["Grammar", "Logic", "Rhetoric", "Arithmetic", "Geometry", "Harmonics", "Cosmology"]
ART_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#fb923c", "#f87171"]

FOCAL_CONCEPTS = [
    (304, "Newtonian Gravitation"),
    (263, "Fourier Transforms"),
    (228, "Quantum Mechanics"),
    (73,  "Boolean Logic Gates"),
    (269, "Transformers & Attention"),
    (317, "Astrophysics & Cosmology"),
]

STAGE_LABELS = [
    (0, "A: Grammar"), (5600, "B: Logic"), (10400, "A': Grammar*"), (16000, "B': Logic (N=3)"),
    (22400, "C: Rhetoric"), (27200, "B'': Logic (N=4)"), (33600, "C': Rhetoric*"),
    (40000, "D: Arithmetic"), (45600, "C''/E (N=6)"), (52000, "E: Geometry"),
    (57600, "D': Arith*"), (63200, "F: Harmonics"), (68000, "G: Cosmology"), (70400, "Tail: Balanced"),
]


def stage_for_step(step: int) -> str:
    lbl = STAGE_LABELS[0][1]
    for s, name in STAGE_LABELS:
        if step >= s:
            lbl = name
    return lbl


def prep_unit_center(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    return X - X.mean(axis=0, keepdims=True)


def unit_rows(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Kx, Ky = X @ X.T, Y @ Y.T
    return float(np.sum(Kx * Ky) / max(np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro"), 1e-12))


def mutual_knn(H1: np.ndarray, H2: np.ndarray, k: int = 15) -> float:
    u1, u2 = unit_rows(H1), unit_rows(H2)
    S1, S2 = u1 @ u1.T, u2 @ u2.T
    np.fill_diagonal(S1, -1e9)
    np.fill_diagonal(S2, -1e9)
    n1 = np.argsort(-S1, axis=1)[:, :k]
    n2 = np.argsort(-S2, axis=1)[:, :k]
    return float(np.mean([len(set(n1[i]).intersection(set(n2[i]))) / float(k) for i in range(len(H1))]))


def platos_key_fit_apply(Z_src: np.ndarray, Z_tgt: np.ndarray, cal_idx: np.ndarray):
    """
    Exact Plato's Key (Hazy Research, Nov 2026) closed-form transition map:
      z_hat = mu_tgt + s * (z_src - mu_src) @ R
    fit STRICTLY on `cal_idx` and applied to ALL concepts!
    """
    mu_s = Z_src[cal_idx].mean(axis=0, keepdims=True)
    mu_t = Z_tgt[cal_idx].mean(axis=0, keepdims=True)
    Xs = Z_src[cal_idx] - mu_s
    Xt = Z_tgt[cal_idx] - mu_t
    R, _ = orthogonal_procrustes(Xs, Xt)
    # Optimal global scalar s minimizing ||s * Xs @ R - Xt||_F^2
    num = float(np.sum((Xs @ R) * Xt))
    den = float(np.sum(Xs * Xs)) + 1e-12
    s = max(0.0, num / den)
    Z_mapped = mu_t + s * ((Z_src - mu_s) @ R)
    return Z_mapped, s, R


def unit_ico_verts():
    t = (1.0 + math.sqrt(5.0)) / 2.0
    V = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ], dtype=np.float64)
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def build_star_hull(u_dirs, radii, ico_v, base_r=0.38):
    """Exact watertight Spherical-Delaunay concave hull lifted to radii."""
    keep_ico = [iv for iv in ico_v if len(u_dirs) == 0 or float((u_dirs @ iv).max()) < 0.93]
    ico_arr = np.array(keep_ico, dtype=np.float64).reshape(-1, 3)
    U_comb = np.vstack([u_dirs, ico_arr]) if len(u_dirs) > 0 else ico_arr
    rng = np.random.default_rng(777 + len(U_comb))
    U_jit = U_comb + rng.normal(0.0, 1e-5, size=U_comb.shape)
    U_jit /= np.linalg.norm(U_jit, axis=1, keepdims=True)
    hull = ConvexHull(U_jit)
    tris = []
    for sim in hull.simplices:
        a, b, c = int(sim[0]), int(sim[1]), int(sim[2])
        va, vb, vc = U_comb[a], U_comb[b], U_comb[c]
        if float(np.dot(np.cross(vb - va, vc - va), va + vb + vc)) < 0:
            tris.append([a, c, b])
        else:
            tris.append([a, b, c])
    r_all = np.concatenate([radii, np.full(len(ico_arr), base_r)])
    pts = U_comb * r_all[:, None]
    return pts, tris, len(u_dirs)


def main():
    t0 = time.time()
    ext = np.load(EXT_NPZ)
    core = np.load(CORE_NPZ)
    main_npz = np.load(MAIN_NPZ)
    main_man = json.load(open(MAIN_MAN))
    bank = json.load(open(CONCEPTS_PATH))
    concepts = bank["concepts"]
    C = len(concepts)
    art_idx = np.array([c["art_idx"] for c in concepts], dtype=np.int32)

    Z_plato_full = ext["Z_plato"].astype(np.float64)  # [318, 128] canonical external Platonic Consensus!
    h_lfm = ext["h_lfm_mean"]
    h_rob = ext["h_rob_mean"]
    h_bge = ext["h_bge_mean"]
    X_lfm = prep_unit_center(h_lfm)
    X_rob = prep_unit_center(h_rob)
    X_bge = prep_unit_center(h_bge)

    steps = core["steps"].tolist()
    M = len(steps)
    h_core_mean = core["h_core_n4_mean"]  # [20, 318, 2048]
    h_core_last = core["h_core_n4_last"]
    h_core_n1 = core["h_core_n1_mean"]

    # Match existing post-coda states at the exact same 20 steps for Core-vs-PostCoda test!
    step_to_main = {e["step"]: i for i, e in enumerate(main_man["catalog"]) if not e["is_twin"]}
    h_coda_mean = np.stack([main_npz["h_n4_mean"][step_to_main[s]] for s in steps], axis=0)

    # Stratified 50/50 split: 159 calibration concepts (fit Plato's Key) -> 159 HELD-OUT test concepts!
    cal_idx, test_idx = [], []
    by_a = {}
    for i, a in enumerate(art_idx): by_a.setdefault(a, []).append(i)
    for a in sorted(by_a):
        for p, idx in enumerate(by_a[a]):
            (cal_idx if p % 2 == 0 else test_idx).append(idx)
    cal_idx = np.array(cal_idx)
    test_idx = np.array(test_idx)

    # Work in k_map=64 compact SVD basis (159 cal >> 64 dim -> strictly overdetermined, zero overfitting!)
    k_map = 64
    Z_plato = Z_plato_full[:, :k_map]  # [318, 64]

    # Compute Random Gaussian Null baseline against External Platonic Space!
    rng = np.random.default_rng(42)
    bands = [("Alien PC 1–4 (Macro)", 0, 4), ("Alien PC 5–16 (Meso)", 4, 16), ("Alien PC 17–64 (Greebles)", 16, 64)]
    null_r2 = {b[0]: [] for b in bands}
    for _ in range(10):
        Xn = prep_unit_center(rng.standard_normal((C, 2048)))
        Un, Sn, _ = np.linalg.svd(Xn, full_matrices=False)
        Zn = Un[:, :k_map] * Sn[:k_map]
        Z_m, _, _ = platos_key_fit_apply(Zn, Z_plato, cal_idx)
        for nm, b0, b1 in bands:
            yt, yp = Z_plato[test_idx, b0:b1], Z_m[test_idx, b0:b1]
            r2 = 1.0 - np.sum((yt - yp) ** 2) / max(np.sum((yt - yt.mean(0, keepdims=True)) ** 2), 1e-12)
            null_r2[nm].append(r2)

    print("=== 1. BRAID MID-LAYER CORE vs POST-CODA AGAINST EXTERNAL PLATONIC SPACE (Step 71k) ===")
    for lbl, H_arr in [
        ("Braid Mid-Layer Core (N=1 mean)", h_core_n1[-1]),
        ("Braid Mid-Layer Core (N=4 mean)", h_core_mean[-1]),
        ("Braid Mid-Layer Core (N=4 last)", h_core_last[-1]),
        ("Braid Post-Coda Output (N=4 mean)", h_coda_mean[-1]),
    ]:
        X = prep_unit_center(H_arr)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        Zm, _, _ = platos_key_fit_apply(U[:, :k_map] * S[:k_map], Z_plato, cal_idx)
        yt, yp = Z_plato[test_idx], Zm[test_idx]
        r2_all = 1.0 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean(0, keepdims=True)) ** 2)
        print(
            f"  {lbl:34s} | mNN15(Consensus)={100*mutual_knn(H_arr, Z_plato_full, 15):4.1f}% | "
            f"mNN15(LFM3)={100*mutual_knn(H_arr, h_lfm, 15):4.1f}% | "
            f"mNN15(RoBERTa)={100*mutual_knn(H_arr, h_rob, 15):4.1f}% | "
            f"mNN15(BGE)={100*mutual_knn(H_arr, h_bge, 15):4.1f}% | "
            f"CKA(Plato)={linear_cka(X, Z_plato_full):.4f} | HeldOut PK-R2={r2_all:+.3f}"
        )

    # Full 20-milestone trajectory of Braid Mid-Layer Core (N=4 mean) into External Platonic Space!
    print("\n=== 2. ZERO-SELF-REFERENCE EXTERNAL PROGRESSIVE GREEBLING (Braid Core -> Alien Z_Plato) ===")
    ext_r2 = {b[0]: [] for b in bands}
    ext_r2_all = []
    mnn15_plato, mnn35_plato = [], []
    mnn15_lfm, mnn15_rob, mnn15_bge = [], [], []
    cka_plato, cka_lfm = [], []
    mapped_all_steps = []  # Full 318 concepts mapped via overdetermined O(32) Plato's Key for 3D viewer!

    # For 3D viewer: fit Plato's Key in k_vis=32 (318 >> 32 -> 10x overdetermined, zero overfit!)
    k_vis = 32
    Z_plato_vis = Z_plato_full[:, :k_vis]
    all_idx = np.arange(C)

    for mi, st in enumerate(steps):
        H = h_core_mean[mi]
        X = prep_unit_center(H)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        Z64 = U[:, :k_map] * S[:k_map]
        # Held-out 50/50 Plato's Key test
        Zm_cv, scale_t, _ = platos_key_fit_apply(Z64, Z_plato, cal_idx)
        yt_all, yp_all = Z_plato[test_idx], Zm_cv[test_idx]
        ext_r2_all.append(float(1.0 - np.sum((yt_all - yp_all) ** 2) / np.sum((yt_all - yt_all.mean(0, keepdims=True)) ** 2)))
        for nm, b0, b1 in bands:
            yt, yp = Z_plato[test_idx, b0:b1], Zm_cv[test_idx, b0:b1]
            r2 = 1.0 - np.sum((yt - yp) ** 2) / max(np.sum((yt - yt.mean(0, keepdims=True)) ** 2), 1e-12)
            ext_r2[nm].append(float(r2))

        # Full 318 O(32) Plato's Key mapping for 3D visualization
        Zm_vis, _, _ = platos_key_fit_apply(U[:, :k_vis] * S[:k_vis], Z_plato_vis, all_idx)
        mapped_all_steps.append(Zm_vis)

        mnn15_plato.append(mutual_knn(H, Z_plato_full, 15))
        mnn35_plato.append(mutual_knn(H, Z_plato_full, 35))
        mnn15_lfm.append(mutual_knn(H, h_lfm, 15))
        mnn15_rob.append(mutual_knn(H, h_rob, 15))
        mnn15_bge.append(mutual_knn(H, h_bge, 15))
        cka_plato.append(linear_cka(X, Z_plato_full))
        cka_lfm.append(linear_cka(X, X_lfm))

    # Print crystal-clear table across key steps + inter-alien ceiling!
    # Also compute Alien-to-Alien held-out Plato's Key ceiling (e.g. LFM3 -> Consensus)!
    alien_ceil = {}
    U_l, S_l, _ = np.linalg.svd(X_lfm, full_matrices=False)
    Zm_lfm, _, _ = platos_key_fit_apply(U_l[:, :k_map] * S_l[:k_map], Z_plato, cal_idx)
    for nm, b0, b1 in bands:
        yt, yp = Z_plato[test_idx, b0:b1], Zm_lfm[test_idx, b0:b1]
        alien_ceil[nm] = float(1.0 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean(0, keepdims=True)) ** 2))

    print(f"  External Held-Out Plato's Key R^2 (159 UNSEEN concepts -> Alien Z_Plato):")
    for nm, _, _ in bands:
        vals = ext_r2[nm]
        nm_null = float(np.mean(null_r2[nm]))
        ceil = alien_ceil[nm]
        # Normalized progress toward LFM3's own alignment with Consensus!
        print(
            f"    {nm:26s} | null={nm_null:+.3f} | LFM3_ceil={ceil:+.3f} | "
            f"@0={vals[0]:+.3f} @1k={vals[1]:+.3f} @5k={vals[4]:+.3f} @10k={vals[6]:+.3f} "
            f"@28k={vals[11]:+.3f} @52k={vals[15]:+.3f} @71k={vals[-1]:+.3f}"
        )
    print(f"\n  PRH Mutual 15-NN vs Alien Models (random 15/317 = 4.7%):")
    for idx in [0, 1, 4, 6, 11, 15, 19]:
        print(
            f"    step {steps[idx]:5d} | Consensus={100*mnn15_plato[idx]:4.1f}% | "
            f"LFM3-1.7B={100*mnn15_lfm[idx]:4.1f}% | RoBERTa={100*mnn15_rob[idx]:4.1f}% | "
            f"BGE={100*mnn15_bge[idx]:4.1f}% | CKA(Plato)={cka_plato[idx]:.4f}"
        )

    # Save quantitative JSON
    stats_out = {
        "steps": steps,
        "alien_lfm3_ceiling_r2": {k: round(v, 4) for k, v in alien_ceil.items()},
        "random_null_r2": {k: round(float(np.mean(v)), 4) for k, v in null_r2.items()},
        "ext_platos_key_r2": {k: [round(x, 4) for x in v] for k, v in ext_r2.items()},
        "ext_platos_key_r2_all": [round(x, 4) for x in ext_r2_all],
        "mnn15_plato": [round(x, 4) for x in mnn15_plato],
        "mnn35_plato": [round(x, 4) for x in mnn35_plato],
        "mnn15_lfm": [round(x, 4) for x in mnn15_lfm],
        "mnn15_rob": [round(x, 4) for x in mnn15_rob],
        "mnn15_bge": [round(x, 4) for x in mnn15_bge],
        "cka_plato": [round(x, 4) for x in cka_plato],
        "cka_lfm": [round(x, 4) for x in cka_lfm],
    }
    with open(os.path.join(PK_DIR, "platos_key_external_metrics.json"), "w") as f:
        json.dump(stats_out, f, indent=2)

    # ── Render 4-Panel Publication PNG (`platos_key_external_greebling.png`) ──
    make_external_png(steps, ext_r2, alien_ceil, null_r2, mnn15_plato, mnn15_lfm, mnn15_rob, mnn15_bge, cka_plato, cka_lfm)

    # ── Build Interactive 3D Ghost-vs-Solid External Platonic Middle-Space Studio ──
    build_ghost_vs_solid_html(
        steps, Z_plato_vis, Z_plato_full, mapped_all_steps, h_core_mean,
        concepts, ext_r2, alien_ceil, mnn15_plato, mnn35_plato, cka_plato,
    )
    print(f"\nALL DONE in {time.time()-t0:.1f}s!")


def make_external_png(steps, ext_r2, alien_ceil, null_r2, mnn15_p, mnn15_l, mnn15_r, mnn15_b, cka_p, cka_l):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16, 10), dpi=165, facecolor="#0b0f17")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.24, left=0.06, right=0.97, top=0.89, bottom=0.08)
    s_k = np.array(steps) / 1000.0
    knots = [(16.0, "N=3"), (27.2, "N=4"), (45.6, "N=6"), (68.0, "Tail")]

    def dec(ax, title, xl, yl):
        ax.set_facecolor("#111827")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#f8fafc", pad=8)
        ax.set_xlabel(xl, fontsize=9.5, color="#cbd5e1")
        ax.set_ylabel(yl, fontsize=9.5, color="#cbd5e1")
        ax.grid(True, alpha=0.14, color="#94a3b8")
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.tick_params(colors="#94a3b8", labelsize=8.5)
        yl_v = ax.get_ylim()
        for xk, lb in knots:
            ax.axvline(xk, color="#64748b", ls="--", lw=0.85, alpha=0.55)
            ax.text(xk + 0.5, yl_v[0] + 0.04 * (yl_v[1] - yl_v[0]), lb, color="#94a3b8", fontsize=7.5, rotation=90, va="bottom")

    bcols = {"Alien PC 1–4 (Macro)": "#38bdf8", "Alien PC 5–16 (Meso)": "#a78bfa", "Alien PC 17–64 (Greebles)": "#fbbf24"}

    # Panel A: Raw Held-Out External Plato's Key R^2 per Alien Spectral Band
    ax1 = fig.add_subplot(gs[0, 0])
    for nm, col in bcols.items():
        ax1.plot(s_k, ext_r2[nm], label=f"{nm} (→ {ext_r2[nm][-1]:+.2f})", color=col, lw=2.4, marker="o", ms=3.5)
        ax1.axhline(alien_ceil[nm], color=col, ls=":", lw=1.2, alpha=0.7)
    ax1.axhline(0.0, color="#64748b", ls="-", lw=0.8, alpha=0.6)
    ax1.set_ylim(-0.15, 0.95)
    dec(ax1, "A. Held-Out Plato's Key R² Into Alien Consensus (Dotted = LFM3 Ceiling)", "Training Step (k)", "Held-Out R² (159 Unseen Concepts)")
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.72, facecolor="#0f172a")

    # Panel B: Normalized Convergence (% of LFM3-1.7B's Own Alignment Ceiling!)
    ax2 = fig.add_subplot(gs[0, 1])
    for nm, col in bcols.items():
        normed = [100.0 * max(0.0, v) / max(alien_ceil[nm], 1e-6) for v in ext_r2[nm]]
        ax2.plot(s_k, normed, label=f"{nm} (→ {normed[-1]:.0f}% of LFM3)", color=col, lw=2.4, marker="o", ms=3.5)
    ax2.axhline(100.0, color="#34d399", ls=":", lw=1.2, label="LFM3-1.7B Alignment Ceiling (100%)")
    ax2.set_ylim(-3, 108)
    dec(ax2, "B. External Greebling Rate (% of Alien LFM3 Ceiling Reached)", "Training Step (k)", "Fraction of LFM3 Alignment Ceiling (%)")
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.72, facecolor="#0f172a")

    # Panel C: PRH Mutual 15-NN Against Each Independent Alien Family!
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(s_k, [100 * x for x in mnn15_p], color="#10b981", lw=2.6, marker="o", ms=3.5, label=f"3-Family Platonic Consensus (→ {100*mnn15_p[-1]:.1f}%)")
    ax3.plot(s_k, [100 * x for x in mnn15_l], color="#38bdf8", lw=2.0, ls="--", label=f"LiquidAI LFM3-1.7B (→ {100*mnn15_l[-1]:.1f}%)")
    ax3.plot(s_k, [100 * x for x in mnn15_b], color="#fbbf24", lw=2.0, ls="-.", label=f"BAAI BGE-Small (→ {100*mnn15_b[-1]:.1f}%)")
    ax3.plot(s_k, [100 * x for x in mnn15_r], color="#f472b6", lw=2.0, ls=":", label=f"RoBERTa-Base (→ {100*mnn15_r[-1]:.1f}%)")
    ax3.axhline(100.0 * 15 / 317, color="#64748b", ls=":", lw=1.0, label="Random Chance (4.7%)")
    ax3.set_ylim(0, max(55, 100 * max(mnn15_p) + 8))
    dec(ax3, "C. PRH Mutual 15-NN Alignment vs 3 Alien Model Families", "Training Step (k)", "Mutual 15-NN Overlap (%)")
    ax3.legend(loc="lower right", fontsize=8, framealpha=0.72, facecolor="#0f172a")

    # Panel D: Global Linear CKA Into External Alien Space (Zero Self-Reference)
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(s_k, cka_p, color="#10b981", lw=2.5, marker="o", ms=3.5, label=f"Braid Core ↔ 3-Family Consensus (→ {cka_p[-1]:.3f})")
    ax4.plot(s_k, cka_l, color="#38bdf8", lw=2.2, ls="--", label=f"Braid Core ↔ LiquidAI LFM3-1.7B (→ {cka_l[-1]:.3f})")
    ax4.set_ylim(0, max(0.85, max(cka_p) + 0.1))
    dec(ax4, "D. Cross-Architecture Linear CKA (Braid Mid-Layer Core → Alien Space)", "Training Step (k)", "Linear CKA")
    ax4.legend(loc="lower right", fontsize=8.2, framealpha=0.72, facecolor="#0f172a")

    fig.suptitle(
        "Zero-Self-Reference Plato's Key Projection: Braid Toroid-520M Core → Frozen LFM3-1.7B + RoBERTa + BGE Consensus",
        fontsize=14, fontweight="bold", color="#f8fafc", y=0.96,
    )
    out_png = os.path.join(ARTIFACT_DIR, "platos_key_external_greebling.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved external Plato's Key figure -> {out_png}")


def build_ghost_vs_solid_html(
    steps, Z_plato_vis, Z_plato_full, mapped_all_steps, h_core_mean,
    concepts, ext_r2, alien_ceil, mnn15_plato, mnn35_plato, cka_plato,
):
    """
    Build the Ghost-vs-Solid 3D Studio in the FIXED EXTERNAL PLATONIC MIDDLE-SPACE:
      - Ghost Target Wireframe = Alien 3-Family Platonic Consensus's top-K concave hull around concept c
      - Solid Morphing Hull    = Braid Toroid-520M(t)'s Plato's-Key-mapped top-K concave hull
      - Vertex Color           = PRH Mutual k-NN status:
                                   Emerald (#10b981) = Mutual Match (Braid & Alien agree!)
                                   Coral   (#f43f5e) = Idiosyncratic (Braid-only false neighbor)
                                   Ghost Cyan Pins   = Unreached Alien Platonic neighbors!
    """
    K_NN = 32
    ico_v = unit_ico_verts()
    U_plato_full = unit_rows(Z_plato_full)
    C = len(concepts)

    concepts_payload = {}
    for fc_idx, fc_short in FOCAL_CONCEPTS:
        # 1. Fixed local 3D tangent frame Q_c derived 100% from ALIEN Z_plato_vis!
        cos_plato = U_plato_full @ U_plato_full[fc_idx]
        cos_plato[fc_idx] = -2.0
        plato_knn = np.argsort(-cos_plato)[:K_NN]
        plato_knn_set = set(plato_knn.tolist())

        # Local 3D PCA of the Alien Platonic neighborhood around c
        top60_p = np.argsort(-cos_plato)[:60]
        _, _, Vt_p = np.linalg.svd(Z_plato_vis[top60_p] - Z_plato_vis[fc_idx], full_matrices=False)
        Q_p = Vt_p[:3].T  # [32, 3] — 100% ALIEN BASIS!

        # 2. Build the FROZEN ALIEN GHOST TARGET CONCAVE HULL (never changes across steps!)
        dZ_p = (Z_plato_vis[plato_knn] - Z_plato_vis[fc_idx]) @ Q_p
        u_p = dZ_p / np.maximum(np.linalg.norm(dZ_p, axis=1, keepdims=True), 1e-8)
        # Normalize alien affinity to crisp radius [0.55 .. 1.15]
        c_p = cos_plato[plato_knn]
        c_lo, c_hi = float(c_p.min()), float(c_p.max()) + 1e-6
        r_p = 0.56 + 0.58 * ((c_p - c_lo) / (c_hi - c_lo))
        ghost_pts, ghost_tris, _ = build_star_hull(u_p, r_p, ico_v, base_r=0.40)

        ghost_meta = [
            {
                "cid": int(j),
                "n": concepts[j]["name"].split(":")[0][:28],
                "a": concepts[j]["art_idx"],
                "cosP": round(float(cos_plato[j]), 3),
                "pos": np.round(ghost_pts[k], 3).tolist(),
            }
            for k, j in enumerate(plato_knn)
        ]

        # 3. For each of the 20 Braid checkpoints, map Braid's mid-layer keys via Plato's Key into Q_p!
        frames = []
        for mi, st in enumerate(steps):
            Zm = mapped_all_steps[mi]  # [318, 32] already mapped by Plato's Key into Z_plato_vis!
            U_br = unit_rows(h_core_mean[mi])
            cos_br = U_br @ U_br[fc_idx]
            cos_br[fc_idx] = -2.0
            braid_knn = np.argsort(-cos_br)[:K_NN]
            braid_knn_set = set(braid_knn.tolist())

            # Project Braid's Plato's-Key-mapped neighbor vectors into the EXACT SAME ALIEN 3D FRAME Q_p!
            dZ_b = (Zm[braid_knn] - Zm[fc_idx]) @ Q_p
            u_b = dZ_b / np.maximum(np.linalg.norm(dZ_b, axis=1, keepdims=True), 1e-8)
            # Radial strength scaled by Braid's excess cosine affinity relative to its own median (zero cone drift!)
            cb = cos_br[braid_knn]
            cb_med = float(np.median(np.delete(cos_br, fc_idx)))
            cb_rel = np.clip((cb - cb_med) / 0.45, 0.0, 1.0)
            r_b = 0.46 + 0.68 * cb_rel

            b_pts, b_tris, n_act = build_star_hull(u_b, r_b, ico_v, base_r=0.38)
            matched_flags = [int(j) in plato_knn_set for j in braid_knn]
            n_match = sum(matched_flags)

            # Color every triangle by PRH Mutual k-NN match status!
            #   Matched vertex = Emerald (#10b981)
            #   Idiosyncratic Braid-only vertex = Coral (#f43f5e)
            #   Unsculpted base anchor = Slate (#243248)
            em = np.array([16.0, 185.0, 129.0])
            co = np.array([244.0, 63.0, 94.0])
            sl = np.array([36.0, 50.0, 72.0])
            v_rgb = np.zeros((len(b_pts), 3))
            for k in range(n_act):
                v_rgb[k] = em if matched_flags[k] else co
            for k in range(n_act, len(b_pts)):
                v_rgb[k] = sl

            tcols = []
            for a, b, c in b_tris:
                wa = 1.0 if a < n_act else 0.35
                wb = 1.0 if b < n_act else 0.35
                wc = 1.0 if c < n_act else 0.35
                rgb = (wa * v_rgb[a] + wb * v_rgb[b] + wc * v_rgb[c]) / (wa + wb + wc)
                tcols.append(f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}")

            b_vmeta = [
                {
                    "cid": int(j),
                    "n": concepts[j]["name"].split(":")[0][:28],
                    "a": concepts[j]["art_idx"],
                    "cosB": round(float(cos_br[j]), 3),
                    "match": matched_flags[k],
                }
                for k, j in enumerate(braid_knn)
            ]
            # Unreached alien vertices (in plato_knn but NOT yet in braid_knn)
            unreached_idx = [k for k, j in enumerate(plato_knn) if int(j) not in braid_knn_set]

            # Mean 3D angular alignment error on matched vertices (measures physical snap-onto-wireframe!)
            match_errs = []
            for k, j in enumerate(braid_knn):
                if int(j) in plato_knn_set:
                    pk = int(np.where(plato_knn == j)[0][0])
                    match_errs.append(float(np.linalg.norm(b_pts[k] - ghost_pts[pk])))
            snap_dist = float(np.mean(match_errs)) if match_errs else 1.5

            frames.append({
                "step": st,
                "stage": stage_for_step(st),
                "nAct": n_act,
                "verts": np.round(b_pts, 3).tolist(),
                "tris": b_tris,
                "tcols": tcols,
                "vmeta": b_vmeta,
                "unreached": unreached_idx,
                "local_mnn_pct": round(100.0 * n_match / K_NN, 1),
                "n_match": n_match,
                "snap_dist": round(snap_dist, 3),
                "matched_list": [concepts[int(j)]["name"].split(":")[0][:28] for k, j in enumerate(braid_knn) if matched_flags[k]][:6],
                "idio_list": [concepts[int(j)]["name"].split(":")[0][:28] for k, j in enumerate(braid_knn) if not matched_flags[k]][:5],
            })

        print(
            f"  [3D Ghost-vs-Solid | {fc_short:24s}] Local Mutual-{K_NN}NN: "
            f"step0={frames[0]['local_mnn_pct']:4.1f}% -> 1k={frames[1]['local_mnn_pct']:4.1f}% -> "
            f"28k={frames[11]['local_mnn_pct']:4.1f}% -> 71k={frames[-1]['local_mnn_pct']:4.1f}% "
            f"(snap dist {frames[1]['snap_dist']:.2f} -> {frames[-1]['snap_dist']:.2f})"
        )
        concepts_payload[str(fc_idx)] = {
            "short": fc_short,
            "full_name": concepts[fc_idx]["name"],
            "art": ART_SHORT[concepts[fc_idx]["art_idx"]],
            "ghostVerts": np.round(ghost_pts, 3).tolist(),
            "ghostTris": ghost_tris,
            "ghostMeta": ghost_meta,
            "frames": frames,
        }

    global_frames = [
        {
            "step": steps[i],
            "mnn15": round(100.0 * mnn15_plato[i], 1),
            "mnn35": round(100.0 * mnn35_plato[i], 1),
            "cka": round(cka_plato[i], 3),
            "r1": round(max(0.0, ext_r2["Alien PC 1–4 (Macro)"][i]) / max(alien_ceil["Alien PC 1–4 (Macro)"], 1e-6), 3),
            "r2": round(max(0.0, ext_r2["Alien PC 5–16 (Meso)"][i]) / max(alien_ceil["Alien PC 5–16 (Meso)"], 1e-6), 3),
            "r3": round(max(0.0, ext_r2["Alien PC 17–64 (Greebles)"][i]) / max(alien_ceil["Alien PC 17–64 (Greebles)"], 1e-6), 3),
            "r1_raw": round(ext_r2["Alien PC 1–4 (Macro)"][i], 3),
            "r2_raw": round(ext_r2["Alien PC 5–16 (Meso)"][i], 3),
            "r3_raw": round(ext_r2["Alien PC 17–64 (Greebles)"][i], 3),
        }
        for i in range(len(steps))
    ]

    payload = {
        "kNN": K_NN,
        "arts": ART_SHORT,
        "artColors": ART_COLORS,
        "focalList": [{"id": str(i), "short": s} for i, s in FOCAL_CONCEPTS],
        "globalFrames": global_frames,
        "concepts": concepts_payload,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Braid Toroid-520M — Plato's Key External Middle-Space Projection</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #060911; color: #e2e8f0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
    overflow: hidden; height: 100vh; display: flex; flex-direction: column;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    padding: 10px 18px; background: #0c1220; border-bottom: 1px solid #1e293b;
  }}
  header h1 {{ font-size: 15px; font-weight: 700; color: #f8fafc; }}
  header .sub {{ font-size: 11.5px; color: #94a3b8; margin-top: 2px; }}
  main {{ flex: 1; display: flex; position: relative; overflow: hidden; }}
  #wrap {{ flex: 1; position: relative; cursor: grab; background: radial-gradient(circle at 50% 45%, #111b30 0%, #060911 72%); }}
  #wrap:active {{ cursor: grabbing; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  #hud {{
    position: absolute; top: 14px; left: 16px; pointer-events: none;
    background: rgba(9, 15, 27, 0.85); border: 1px solid #263754; border-radius: 8px; padding: 9px 13px; max-width: 430px;
  }}
  #hud .ht {{ font-size: 13px; font-weight: 700; color: #f8fafc; }}
  #hud .hd {{ font-size: 11px; color: #94a3b8; margin-top: 3px; line-height: 1.4; }}
  #tip {{
    position: absolute; pointer-events: none; display: none;
    background: rgba(7, 11, 20, 0.96); border: 1px solid #38bdf8; border-radius: 8px;
    padding: 8px 11px; font-size: 11.5px; max-width: 285px; z-index: 25; box-shadow: 0 8px 24px rgba(0,0,0,0.65);
  }}
  aside {{
    width: 340px; background: #0b111e; border-left: 1px solid #1e293b;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto;
  }}
  .card {{ background: #101829; border: 1px solid #1e2c44; border-radius: 8px; padding: 10px 12px; }}
  .card h3 {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.85px; color: #94a3b8; margin-bottom: 7px; }}
  select {{
    width: 100%; background: #0a101d; color: #f8fafc; border: 1px solid #2d3f5e;
    border-radius: 6px; padding: 6px 8px; font-size: 12px; cursor: pointer;
  }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .stat {{ background: #090e19; padding: 6px 8px; border-radius: 6px; border: 1px solid #192438; }}
  .stat .k {{ font-size: 10px; color: #64748b; }}
  .stat .v {{ font-size: 14px; font-weight: 700; color: #f8fafc; margin-top: 1px; font-variant-numeric: tabular-nums; }}
  .bar-row {{ display: flex; align-items: center; gap: 6px; margin-bottom: 5px; font-size: 11px; }}
  .bar-lbl {{ width: 92px; color: #cbd5e1; white-space: nowrap; }}
  .bar-bg {{ flex: 1; height: 8px; background: #070b14; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.12s; }}
  .bar-val {{ width: 46px; text-align: right; color: #94a3b8; font-variant-numeric: tabular-nums; }}
  .tag {{ font-size: 10.5px; padding: 3px 6px; border-radius: 4px; margin-bottom: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .tag-m {{ background: rgba(16,185,129,0.14); border-left: 3px solid #10b981; color: #d1fae5; }}
  .tag-i {{ background: rgba(244,63,94,0.14); border-left: 3px solid #f43f5e; color: #ffe4e6; }}
  .chk {{ display: flex; align-items: center; gap: 6px; font-size: 11.5px; color: #cbd5e1; margin-bottom: 5px; cursor: pointer; }}
  footer {{
    background: #0c1220; border-top: 1px solid #1e293b; padding: 10px 18px;
    display: flex; align-items: center; gap: 14px;
  }}
  #playBtn {{
    background: #10b981; color: #04101c; border: none; border-radius: 6px;
    padding: 7px 14px; font-weight: 700; font-size: 12px; cursor: pointer; min-width: 74px;
  }}
  #scrub {{ flex: 1; accent-color: #10b981; cursor: pointer; }}
  #stepTxt {{ font-variant-numeric: tabular-nums; font-size: 13px; font-weight: 700; min-width: 210px; text-align: right; color: #f8fafc; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Plato's Key External Middle-Space — Braid Toroid-520M Core → Alien Platonic Consensus</h1>
    <div class="sub">Zero Self-Reference · Target Wireframe = Frozen LFM3-1.7B + RoBERTa-Base + BGE-Small Consensus · Colored by PRH Mutual k-NN</div>
  </div>
</header>

<main>
  <div id="wrap">
    <canvas id="cv"></canvas>
    <div id="hud">
      <div class="ht" id="hudTitle">—</div>
      <div class="hd">
        <span style="color:#38bdf8"><b>Ghost Cyan Wireframe</b></span> = Frozen Alien Platonic Target (LFM3+RoBERTa+BGE).<br>
        <span style="color:#10b981"><b>Emerald Solid</b></span> = PRH Mutual k-NN Match (Braid &amp; Alien agree!) ·
        <span style="color:#f43f5e"><b>Coral Solid</b></span> = Idiosyncratic (Braid-only).
      </div>
    </div>
    <div id="tip"></div>
  </div>
  <aside>
    <div class="card">
      <h3>Focal Concept (Alien Platonic Frame)</h3>
      <select id="cSel"></select>
      <div id="stageLbl" style="font-size:12px;font-weight:700;color:#10b981;margin-top:8px;">—</div>
    </div>
    <div class="card">
      <h3>Zero-Self-Reference Alignment</h3>
      <div class="grid2" id="stats"></div>
    </div>
    <div class="card">
      <h3>External Alien Band Lock-In (% of LFM3 Ceiling)</h3>
      <div id="bandBars"></div>
    </div>
    <div class="card">
      <h3>Matched (Emerald) vs Idiosyncratic (Coral)</h3>
      <div id="listsBox" style="max-height:175px;overflow-y:auto;"></div>
    </div>
    <div class="card">
      <h3>Overlays</h3>
      <label class="chk"><input type="checkbox" id="chkGhost" checked> Frozen Alien Target Wireframe (LFM3+RoB+BGE)</label>
      <label class="chk"><input type="checkbox" id="chkSolid" checked> Braid Mapped Solid Concave Hull (Plato's Key)</label>
      <label class="chk"><input type="checkbox" id="chkLinks" checked> Snap-Tethers (Matched Braid ↔ Alien Target)</label>
      <label class="chk"><input type="checkbox" id="chkUnreached" checked> Unreached Alien Target Pins (Hollow Cyan)</label>
      <label class="chk"><input type="checkbox" id="chkLabels" checked> Top Concept Callouts</label>
      <label class="chk"><input type="checkbox" id="chkSpin" checked> Gentle Turntable Orbit</label>
    </div>
  </aside>
</main>

<footer>
  <button id="playBtn">▶ Play</button>
  <input id="scrub" type="range" min="0" max="19" value="19">
  <div id="stepTxt">Step 71,000</div>
</footer>

<script>
const D = {json.dumps(payload, separators=(",", ":"))};

let conceptKey = D.focalList[0].id;
let frameIdx = D.globalFrames.length - 1;
let playing = false;
let yaw = 0.65, pitch = 0.35, zoom = 1.05;
let dragging = false, lx = 0, ly = 0;
let hoverNodes = [];

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const wrap = document.getElementById("wrap");
const scrub = document.getElementById("scrub");
const cSel = document.getElementById("cSel");
const tip = document.getElementById("tip");

D.focalList.forEach(f => {{
  const o = document.createElement("option"); o.value = f.id; o.textContent = f.short; cSel.appendChild(o);
}});
scrub.max = D.globalFrames.length - 1;
scrub.value = frameIdx;

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  cv.width = wrap.clientWidth * dpr;
  cv.height = wrap.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener("resize", resize);
resize();

const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const norm = a => {{ const l = Math.hypot(a[0], a[1], a[2]) || 1e-9; return [a[0]/l, a[1]/l, a[2]/l]; }};
function hex2rgb(h) {{ const n = parseInt(h.slice(1), 16); return [(n>>16)&255, (n>>8)&255, n&255]; }}

const L1 = norm([-0.55, 0.72, 0.65]);
const L2 = norm([0.75, -0.35, -0.45]);
const H1 = norm([-0.55, 0.72, 1.65]);

function shade(baseRGB, nView, alpha=0.88) {{
  const d1 = Math.max(0, dot(nView, L1));
  const d2 = Math.max(0, dot(nView, L2));
  const spec = Math.pow(Math.max(0, dot(nView, H1)), 26) * 75;
  const r = Math.min(255, baseRGB[0]*(0.22 + 0.80*d1) + 25*d2 + spec);
  const g = Math.min(255, baseRGB[1]*(0.24 + 0.78*d1) + 52*d2 + spec);
  const b = Math.min(255, baseRGB[2]*(0.30 + 0.76*d1) + 90*d2 + spec);
  return `rgba(${{r|0}},${{g|0}},${{b|0}},${{alpha}})`;
}}

function rot(p) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = p[0]*cy - p[2]*sy, z1 = p[0]*sy + p[2]*cy;
  return [x1, p[1]*cp - z1*sp, p[1]*sp + z1*cp];
}}
function proj(pv, W, H) {{
  const persp = 4.2 / (4.2 - pv[2]);
  const sc = Math.min(W, H) * 0.31 * zoom * persp;
  return [W*0.5 + pv[0]*sc, H*0.5 - pv[1]*sc, pv[2], persp];
}}

function barRow(lbl, frac, col, txt) {{
  const p = Math.max(0, Math.min(100, frac * 100));
  return `<div class="bar-row"><div class="bar-lbl">${{lbl}}</div><div class="bar-bg"><div class="bar-fill" style="width:${{p.toFixed(1)}}%;background:${{col}}"></div></div><div class="bar-val">${{txt}}</div></div>`;
}}

function updateUI() {{
  const cObj = D.concepts[conceptKey];
  const f = cObj.frames[frameIdx];
  const gf = D.globalFrames[frameIdx];
  document.getElementById("stepTxt").textContent = `Step ${{f.step.toLocaleString()}} (${{(f.step/800).toFixed(1)}}%)`;
  document.getElementById("stageLbl").textContent = f.stage;
  document.getElementById("hudTitle").textContent = `${{cObj.short}} — Local PRH Mutual-${{D.kNN}}NN: ${{f.local_mnn_pct}}% (${{f.n_match}}/${{D.kNN}})`;

  const sb = (k, v) => `<div class="stat"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`;
  document.getElementById("stats").innerHTML =
    sb(`Local Mutual-${{D.kNN}}NN`, `${{f.local_mnn_pct}}%`) +
    sb("Global Mutual-15NN", `${{gf.mnn15}}%`) +
    sb("Alien Consensus CKA", gf.cka.toFixed(3)) +
    sb("3D Snap Error", f.snap_dist.toFixed(2));

  document.getElementById("bandBars").innerHTML =
    barRow("Alien PC 1–4", gf.r1, "#38bdf8", `R²=${{gf.r1_raw.toFixed(2)}}`) +
    barRow("Alien PC 5–16", gf.r2, "#a78bfa", `R²=${{gf.r2_raw.toFixed(2)}}`) +
    barRow("Alien PC 17–64", gf.r3, "#fbbf24", `R²=${{gf.r3_raw.toFixed(2)}}`);

  let html = "";
  f.matched_list.forEach(nm => html += `<div class="tag tag-m">✓ ${{nm}}</div>`);
  f.idio_list.forEach(nm => html += `<div class="tag tag-i">✕ ${{nm}}</div>`);
  document.getElementById("listsBox").innerHTML = html;
}}

cSel.onchange = () => {{ conceptKey = cSel.value; updateUI(); }};
scrub.oninput = () => {{ frameIdx = parseInt(scrub.value); updateUI(); }};
document.getElementById("playBtn").onclick = () => {{
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "⏸ Pause" : "▶ Play";
  if (playing && frameIdx >= parseInt(scrub.max)) {{ frameIdx = 0; scrub.value = 0; updateUI(); }}
}};

wrap.onmousedown = e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }};
window.onmouseup = () => {{ dragging = false; }};
window.onmousemove = e => {{
  if (dragging) {{
    yaw += (e.clientX - lx) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY;
  }}
  const rect = cv.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = -1, bestD = 196;
  for (let i = 0; i < hoverNodes.length; i++) {{
    const dx = hoverNodes[i].sx - mx, dy = hoverNodes[i].sy - my;
    if (dx*dx + dy*dy < bestD) {{ bestD = dx*dx + dy*dy; best = i; }}
  }}
  if (best >= 0) {{
    const nd = hoverNodes[best];
    tip.style.display = "block";
    tip.style.left = Math.min(rect.width - 290, mx + 14) + "px";
    tip.style.top = Math.max(8, my - 12) + "px";
    if (nd.kind === "braid") {{
      const badge = nd.match ? `<span style="color:#10b981;font-weight:700">✓ PRH MUTUAL k-NN MATCH</span>` : `<span style="color:#f43f5e;font-weight:700">✕ IDIOSYNCRATIC (BRAID-ONLY)</span>`;
      tip.innerHTML = `<div style="font-weight:700;color:#f8fafc">${{nd.n}}</div><div style="margin-top:3px">${{badge}}</div><div style="color:#94a3b8;margin-top:2px">Braid Core cos = ${{nd.cosB}}</div>`;
    }} else {{
      tip.innerHTML = `<div style="font-weight:700;color:#38bdf8">${{nd.n}}</div><div style="color:#94a3b8;margin-top:2px">Unreached Alien Platonic Neighbor (LFM3+RoB+BGE cos = ${{nd.cosP}})</div>`;
    }}
  }} else {{
    tip.style.display = "none";
  }}
}};
wrap.onwheel = e => {{
  e.preventDefault();
  zoom = Math.max(0.5, Math.min(2.6, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
}};

let lastTick = 0;
function draw(ts) {{
  if (document.getElementById("chkSpin").checked && !dragging) yaw += 0.005;
  if (playing && ts - lastTick > 260) {{
    lastTick = ts;
    const mx = parseInt(scrub.max);
    if (frameIdx < mx) {{ frameIdx++; scrub.value = frameIdx; updateUI(); }}
    else {{ playing = false; document.getElementById("playBtn").textContent = "▶ Play"; }}
  }}

  const W = wrap.clientWidth, H = wrap.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const cObj = D.concepts[conceptKey];
  const f = cObj.frames[frameIdx];
  hoverNodes = [];

  const rG = cObj.ghostVerts.map(rot);
  const pG = rG.map(v => proj(v, W, H));
  const rB = f.verts.map(rot);
  const pB = rB.map(v => proj(v, W, H));

  // Map cid -> ghost screen point for snap tethers
  const ghostByCid = {{}};
  cObj.ghostMeta.forEach((gm, k) => {{ ghostByCid[gm.cid] = {{ p: pG[k], r: rG[k] }}; }});

  // 1. Frozen Alien Platonic Target Wireframe (back layer)
  if (document.getElementById("chkGhost").checked) {{
    ctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
    ctx.lineWidth = 0.9;
    for (const [a, b, c] of cObj.ghostTris) {{
      const pa = pG[a], pb = pG[b], pc = pG[c];
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.lineTo(pc[0], pc[1]); ctx.closePath(); ctx.stroke();
    }}
  }}

  // 2. Braid's Plato's-Key-Mapped Solid Concave Hull
  if (document.getElementById("chkSolid").checked) {{
    const tris = [];
    for (let i = 0; i < f.tris.length; i++) {{
      const [a, b, c] = f.tris[i];
      const va = rB[a], vb = rB[b], vc = rB[c];
      const n = norm(cross(sub(vb, va), sub(vc, va)));
      const cz = (va[2] + vb[2] + vc[2]) / 3.0;
      if (n[2] < -0.18) continue;
      tris.push({{ z: cz, n, pa: pB[a], pb: pB[b], pc: pB[c], col: f.tcols[i] }});
    }}
    tris.sort((a, b) => a.z - b.z);
    for (const t of tris) {{
      ctx.beginPath(); ctx.moveTo(t.pa[0], t.pa[1]); ctx.lineTo(t.pb[0], t.pb[1]); ctx.lineTo(t.pc[0], t.pc[1]); ctx.closePath();
      ctx.fillStyle = shade(hex2rgb(t.col), t.n, 0.84);
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.18)";
      ctx.lineWidth = 0.65;
      ctx.stroke();
    }}
  }}

  // 3. Snap-tethers connecting matched Braid vertices directly to their Alien Target positions!
  if (document.getElementById("chkLinks").checked) {{
    ctx.strokeStyle = "rgba(16, 185, 129, 0.65)";
    ctx.lineWidth = 1.25;
    for (let k = 0; k < f.nAct; k++) {{
      const vm = f.vmeta[k];
      if (!vm.match) continue;
      const g = ghostByCid[vm.cid];
      if (!g) continue;
      ctx.beginPath(); ctx.moveTo(pB[k][0], pB[k][1]); ctx.lineTo(g.p[0], g.p[1]); ctx.stroke();
    }}
  }}

  // 4. Unreached Alien Platonic Target Pins (hollow glowing cyan rings)
  if (document.getElementById("chkUnreached").checked) {{
    for (const uk of f.unreached) {{
      const rv = rG[uk], pv = pG[uk], gm = cObj.ghostMeta[uk];
      ctx.strokeStyle = rv[2] > 0 ? "rgba(56,189,248,0.88)" : "rgba(56,189,248,0.32)";
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(pv[0], pv[1], 4.0, 0, Math.PI*2); ctx.stroke();
      hoverNodes.push({{ kind: "ghost", sx: pv[0], sy: pv[1], n: gm.n, cosP: gm.cosP }});
    }}
  }}

  // 5. Braid Active Concept Vertices (Emerald=Matched, Coral=Idiosyncratic)
  const labelCands = [];
  for (let k = 0; k < f.nAct; k++) {{
    const rv = rB[k], pv = pB[k], vm = f.vmeta[k];
    if (rv[2] < -0.2) continue;
    ctx.fillStyle = vm.match ? "#10b981" : "#f43f5e";
    ctx.beginPath(); ctx.arc(pv[0], pv[1], vm.match ? 4.4 : 3.4, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = vm.match ? 1.2 : 0.7; ctx.stroke();
    hoverNodes.push({{ kind: "braid", sx: pv[0], sy: pv[1], n: vm.n, cosB: vm.cosB, match: vm.match }});
    if (rv[2] > 0.25) labelCands.push({{ sx: pv[0], sy: pv[1], n: vm.n, match: vm.match, cosB: vm.cosB }});
  }}

  // Origin core
  const o = proj([0,0,0], W, H);
  ctx.fillStyle = "#ffffff";
  ctx.beginPath(); ctx.arc(o[0], o[1], 3.8, 0, Math.PI*2); ctx.fill();

  if (document.getElementById("chkLabels").checked) {{
    labelCands.sort((a, b) => (b.match ? 0.5 : 0) + b.cosB - ((a.match ? 0.5 : 0) + a.cosB));
    ctx.font = "600 10px Inter, sans-serif";
    for (const lc of labelCands.slice(0, 7)) {{
      const txt = (lc.match ? "✓ " : "✕ ") + lc.n;
      const tw = ctx.measureText(txt).width;
      ctx.fillStyle = "rgba(6,9,17,0.84)";
      ctx.fillRect(lc.sx + 7, lc.sy - 8, tw + 8, 14);
      ctx.strokeStyle = lc.match ? "#10b981" : "#f43f5e"; ctx.lineWidth = 0.9;
      ctx.strokeRect(lc.sx + 7, lc.sy - 8, tw + 8, 14);
      ctx.fillStyle = lc.match ? "#d1fae5" : "#ffe4e6";
      ctx.fillText(txt, lc.sx + 11, lc.sy + 2.5);
    }}
  }}
  requestAnimationFrame(draw);
}}

updateUI();
requestAnimationFrame(draw);
</script>
</body>
</html>
"""
    out_html = os.path.join(ARTIFACT_DIR, "platos_key_middle_space.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"SAVED Plato's Key Ghost-vs-Solid 3D Studio -> {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
