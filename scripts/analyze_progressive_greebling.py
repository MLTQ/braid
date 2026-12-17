#!/usr/bin/env python3
"""
Rigorous Quantitative Falsification Suite for Braid 520M "Progressive Greebling"
& Platonic Representation Evolution across 74 checkpoints (Step ~50 -> 71,000).

Zero-overfitting methods:
  1. Rotation-Invariant Band-Specific CKA (no fitted rotation; includes random null control)
  2. Cross-Validated Held-Out O(64) Procrustes R^2 per Spectral Band (PC 1-4, 5-16, 17-64)
  3. Intrinsic Relational Impulse Maps (||s_c(t) - s_c(t-1)||_2) at every Spiral knot & maxN unlock
  4. DAG Prerequisite Geodesic Alignment (Spearman rho vs K->22 DAG shortest-path distance)
     + Parent-to-Child "Budding / Greebling" radial separation test
  5. Twin-Branch Fork Control (26k & 50k Colab handoff forks) + RankMe Effective Dimensionality
  6. Test-Time Torus Micro-Greebling (N = 1 -> 2 -> 3 -> 4 -> 6 -> 8 within a single forward pass)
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
CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
ARTIFACT_DIR = "/home/m/.gemini/antigravity/brain/58ac4c98-0249-4324-9f82-b8f493b0973b"

# Exact Spiral curriculum knots from spiral_500m.json (step = p * 80000)
SPIRAL_KNOTS = [
    (0,     "A: Grammar",       2, [0.68, 0.14, 0.08, 0.04, 0.03, 0.02, 0.01]),
    (5600,  "B: Logic",         2, [0.30, 0.44, 0.12, 0.06, 0.04, 0.02, 0.02]),
    (10400, "A': Grammar*",     2, [0.54, 0.24, 0.10, 0.05, 0.03, 0.02, 0.02]),
    (16000, "B': Logic (N=3)",  3, [0.22, 0.42, 0.18, 0.08, 0.05, 0.03, 0.02]),
    (22400, "C: Rhetoric",      3, [0.12, 0.20, 0.42, 0.11, 0.08, 0.04, 0.03]),
    (27200, "B'': Logic (N=4)", 4, [0.12, 0.36, 0.24, 0.12, 0.08, 0.04, 0.04]),
    (33600, "C': Rhetoric*",    4, [0.08, 0.16, 0.38, 0.18, 0.11, 0.05, 0.04]),
    (40000, "D: Arithmetic",    4, [0.07, 0.14, 0.18, 0.36, 0.14, 0.06, 0.05]),
    (45600, "C''/E (N=6)",      6, [0.07, 0.14, 0.26, 0.22, 0.18, 0.07, 0.06]),
    (52000, "E: Geometry",      6, [0.06, 0.12, 0.16, 0.20, 0.30, 0.09, 0.07]),
    (57600, "D': Arith*",       6, [0.06, 0.12, 0.16, 0.26, 0.20, 0.12, 0.08]),
    (63200, "F: Harmonics",     6, [0.06, 0.12, 0.18, 0.18, 0.20, 0.16, 0.10]),
    (68000, "G: Cosmology",     6, [0.07, 0.14, 0.20, 0.18, 0.18, 0.10, 0.13]),
    (70400, "Tail: Balanced",   6, [0.10, 0.15, 0.24, 0.18, 0.17, 0.08, 0.08]),
    (80000, "Final 80k",        6, [0.10, 0.15, 0.24, 0.18, 0.17, 0.08, 0.08]),
]

ART_SHORT = ["Grammar", "Logic", "Rhetoric", "Arithmetic", "Geometry", "Harmonics", "Cosmology"]
ART_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#fb923c", "#f87171"]
BANDS = [
    ("PC 1–4 (Macro Shape)",      0, 4,   "#38bdf8"),
    ("PC 5–16 (Meso Structure)",  4, 16,  "#a78bfa"),
    ("PC 17–64 (Fine Greebles)",  16, 64, "#fbbf24"),
    ("PC 65–192 (Micro Detail)",  64, 192,"#f87171"),
]


def get_curriculum_at(step: float):
    for i in range(len(SPIRAL_KNOTS) - 1):
        s0, name0, n0, w0 = SPIRAL_KNOTS[i]
        s1, name1, n1, w1 = SPIRAL_KNOTS[i + 1]
        if s0 <= step <= s1:
            t = 0.0 if s1 == s0 else (step - s0) / (s1 - s0)
            w = [(1 - t) * a + t * b for a, b in zip(w0, w1)]
            return name0, n0, w
    return SPIRAL_KNOTS[-1][1], SPIRAL_KNOTS[-1][2], SPIRAL_KNOTS[-1][3]


def preprocess_cloud(H: np.ndarray, unit_norm: bool = True) -> np.ndarray:
    """Row L2-normalize (optional) and center across concepts."""
    X = H.astype(np.float64)
    if unit_norm:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.maximum(norms, 1e-8)
    X = X - X.mean(axis=0, keepdims=True)
    return X


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Kx = X @ X.T
    Ky = Y @ Y.T
    num = np.sum(Kx * Ky)
    den = np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro")
    return float(num / max(den, 1e-12))


def rankme(X: np.ndarray) -> float:
    """Effective rank exp(H(p)) of singular value spectrum."""
    s = np.linalg.svd(X, compute_uv=False)
    s = s[s > 1e-10]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def participation_ratio(X: np.ndarray) -> float:
    """(sum lambda_i)^2 / sum lambda_i^2 where lambda_i = s_i^2."""
    s = np.linalg.svd(X, compute_uv=False)
    lam = s ** 2
    return float((lam.sum() ** 2) / max((lam ** 2).sum(), 1e-12))


def band_gram_cka_series(X_list, X_ref):
    """
    Zero-fitted-parameter spectral band lock-in metric:
      Let X_ref = U S V^T. For each spectral band b = [i0:i1],
      the target band Gram matrix is K_b(T) = U_b diag(S_b^2) U_b^T,
      and the projector onto band b's concept subspace is P_b = U_b U_b^T.
      We compute TWO complementary zero-fit metrics:
        1. `band_subspace_cka`: corr(P_b K(t) P_b, K_b(T)) -> exact alignment of
           checkpoint t's pairwise geometry projected onto band b's concept modes!
        2. `band_energy_capture`: ||P_b X(t)||_F^2 / ||X(t)||_F^2 relative to final
           band variance share (checks whether band b variance emerges early or late).
    """
    U, S, _ = np.linalg.svd(X_ref, full_matrices=False)
    results = {name: {"subspace_cka": [], "global_overlap": [], "energy_ratio": []} for name, _, _, _ in BANDS}
    total_ref_var = float(np.sum(S ** 2))

    # Precompute band projectors & target band Gram matrices
    band_info = []
    for name, i0, i1, _ in BANDS:
        Ub = U[:, i0:i1]
        Sb = S[i0:i1]
        Kb_ref = (Ub * (Sb ** 2)) @ Ub.T  # [C, C]
        norm_Kb_ref = np.linalg.norm(Kb_ref, "fro")
        # In the Ub coordinates (|b| x |b|), K_b(T) is simply diag(Sb^2)!
        diag_Sb2 = np.diag(Sb ** 2)
        ref_share = float(np.sum(Sb ** 2) / total_ref_var)
        band_info.append((name, Ub, diag_Sb2, norm_Kb_ref, ref_share))

    for X in X_list:
        K = X @ X.T
        norm_K = np.linalg.norm(K, "fro")
        tot_var = float(np.trace(K))
        for name, Ub, diag_Sb2, norm_Kb_ref, ref_share in band_info:
            # P_b K(t) P_b has identical Frobenius inner products to A = Ub^T K(t) Ub (|b| x |b|)!
            A = Ub.T @ K @ Ub
            norm_A = np.linalg.norm(A, "fro")
            num = float(np.sum(A * diag_Sb2))
            sub_cka = num / max(norm_A * norm_Kb_ref, 1e-12)
            glob_ov = num / max(norm_K * norm_Kb_ref, 1e-12)
            # Band variance fraction relative to final band share
            b_var = float(np.trace(A)) / max(tot_var, 1e-12)
            results[name]["subspace_cka"].append(sub_cka)
            results[name]["global_overlap"].append(glob_ov)
            results[name]["energy_ratio"].append(b_var / max(ref_share, 1e-12))
    return results, S


def cv_procrustes_band_r2(X_list, X_ref, art_indices, k_dim: int = 64):
    """
    Overfit-proof 50/50 stratified cross-validated Orthogonal Procrustes in top-k PCA space:
      - Fit R_t in O(k_dim) on 159 train concepts (strictly overdetermined: 159 > 64)
      - Evaluate R^2(t) on the 159 HELD-OUT test concepts in each spectral band!
      - Random Gaussian cloud scores R^2 <= 0 on all bands!
    """
    C = X_ref.shape[0]
    # Deterministic stratified 50/50 split by Liberal Art
    train_idx, test_idx = [], []
    by_art = {}
    for i, a in enumerate(art_indices):
        by_art.setdefault(a, []).append(i)
    for a in sorted(by_art):
        idxs = by_art[a]
        for pos, idx in enumerate(idxs):
            if pos % 2 == 0:
                train_idx.append(idx)
            else:
                test_idx.append(idx)
    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)

    # Reference coordinates in top-k PCA basis of X_ref
    U_ref, S_ref, Vt_ref = np.linalg.svd(X_ref, full_matrices=False)
    Z_ref = U_ref[:, :k_dim] * S_ref[:k_dim]  # [C, k_dim]

    cv_bands = [b for b in BANDS if b[2] <= k_dim]
    r2_out = {name: [] for name, _, _, _ in cv_bands}
    r2_overall = []

    for X in X_list:
        Ut, St, _ = np.linalg.svd(X, full_matrices=False)
        Z_t = Ut[:, :k_dim] * St[:k_dim]  # [C, k_dim]
        # Fit orthogonal Procrustes ONLY on train_idx
        R, _ = orthogonal_procrustes(Z_t[train_idx], Z_ref[train_idx])
        Z_pred_test = Z_t[test_idx] @ R
        Z_true_test = Z_ref[test_idx]

        # Overall held-out R^2
        ss_res = np.sum((Z_true_test - Z_pred_test) ** 2)
        ss_tot = np.sum((Z_true_test - Z_true_test.mean(axis=0, keepdims=True)) ** 2)
        r2_overall.append(float(1.0 - ss_res / max(ss_tot, 1e-12)))

        # Per spectral band held-out R^2
        for name, i0, i1, _ in cv_bands:
            yt = Z_true_test[:, i0:i1]
            yp = Z_pred_test[:, i0:i1]
            sr = np.sum((yt - yp) ** 2)
            st = np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2)
            r2_out[name].append(float(1.0 - sr / max(st, 1e-12)))

    return r2_out, r2_overall


def align_for_3d_viewer(X_list, X_ref, k_align: int = 32):
    """
    Overdetermined O(32) Procrustes alignment (C=318 >> 32) onto X_ref's top-32 PCA basis.
    Returns coords [T, C, 9] (PC 1-3 Macro, PC 4-6 Mid, PC 7-9 Greebles) + explained variance.
    """
    U_ref, S_ref, _ = np.linalg.svd(X_ref, full_matrices=False)
    Z_ref = U_ref[:, :k_align] * S_ref[:k_align]
    var_pct = (S_ref ** 2) / np.sum(S_ref ** 2) * 100.0

    coords = np.empty((len(X_list), X_ref.shape[0], 9), dtype=np.float32)
    for ti, X in enumerate(X_list):
        Ut, St, _ = np.linalg.svd(X, full_matrices=False)
        Z_t = Ut[:, :k_align] * St[:k_align]
        R, _ = orthogonal_procrustes(Z_t, Z_ref)
        Z_al = Z_t @ R
        coords[ti] = Z_al[:, :9].astype(np.float32)
    return coords, var_pct


def find_lockin_step(steps, vals, threshold):
    for s, v in zip(steps, vals):
        if v >= threshold:
            return int(s)
    return None


def main():
    print("Loading extracted trajectories & concept DAG...")
    data = np.load(NPZ_PATH)
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    bank = json.load(open(CONCEPTS_PATH, "r", encoding="utf-8"))

    catalog = manifest["catalog"]
    telemetry = manifest["telemetry"]
    concepts = bank["concepts"]
    edges = bank["induced_edges"]
    dag_dist = np.array(bank["dag_dist_matrix"], dtype=np.int32)
    C = len(concepts)
    art_idx = np.array([c["art_idx"] for c in concepts], dtype=np.int32)
    depths = np.array([c["depth"] for c in concepts], dtype=np.int32)

    # Separate main chronological trajectory (72 frames) vs 2 twin branches (26k & 50k)
    main_indices = [i for i, e in enumerate(catalog) if not e["is_twin"]]
    twin_indices = [i for i, e in enumerate(catalog) if e["is_twin"]]
    steps = [catalog[i]["step"] for i in main_indices]
    T = len(main_indices)
    print(f"Main trajectory: {T} checkpoints (step {steps[0]} -> {steps[-1]}), Twins: {len(twin_indices)}")

    h_n4_all = data["h_n4_mean"]
    h_n4_last_all = data["h_n4_last"]
    h_n1_all = data["h_n1_mean"]
    h_pre_all = data["h_pre_mean"]
    nll_n4_all = data["nll_n4"]
    nll_n1_all = data["nll_n1"]

    X_n4 = [preprocess_cloud(h_n4_all[i], unit_norm=True) for i in main_indices]
    X_n4_raw = [preprocess_cloud(h_n4_all[i], unit_norm=False) for i in main_indices]
    X_last = [preprocess_cloud(h_n4_last_all[i], unit_norm=True) for i in main_indices]
    X_n1 = [preprocess_cloud(h_n1_all[i], unit_norm=True) for i in main_indices]
    X_pre = [preprocess_cloud(h_pre_all[i], unit_norm=True) for i in main_indices]
    X_ref = X_n4[-1]

    # ── TEST 1: Spectral Band Lock-In (Zero-fit Band-CKA + Cross-Validated O(64) Procrustes) ──
    print("\n=== TEST 1: SPECTRAL BAND LOCK-IN (PROGRESSIVE GREEBLING CORE TEST) ===")
    band_cka_n4, S_ref = band_gram_cka_series(X_n4, X_ref)
    band_cka_raw, _ = band_gram_cka_series(X_n4_raw, X_n4_raw[-1])
    band_cka_last, _ = band_gram_cka_series(X_last, X_last[-1])
    band_cka_n1, _ = band_gram_cka_series(X_n1, X_n1[-1])

    # Random Gaussian Null Control (10 draws averaged)
    rng = np.random.default_rng(42)
    null_clouds = [preprocess_cloud(rng.standard_normal((C, 2048)), unit_norm=True) for _ in range(10)]
    band_cka_null, _ = band_gram_cka_series(null_clouds, X_ref)
    null_cv_r2, _ = cv_procrustes_band_r2(null_clouds, X_ref, art_idx, k_dim=64)

    cv_r2_n4, cv_r2_overall = cv_procrustes_band_r2(X_n4, X_ref, art_idx, k_dim=64)
    cv_r2_last, _ = cv_procrustes_band_r2(X_last, X_last[-1], art_idx, k_dim=64)

    print("  [A] Zero-Fit Rotation-Invariant Band Subspace CKA (vs Final Step 71k):")
    band_summary = {}
    for name, i0, i1, _ in BANDS:
        vals = band_cka_n4[name]["subspace_cka"]
        null_m = float(np.mean(band_cka_null[name]["subspace_cka"]))
        t50 = find_lockin_step(steps, vals, 0.50)
        t75 = find_lockin_step(steps, vals, 0.75)
        t90 = find_lockin_step(steps, vals, 0.90)
        v_10k = vals[steps.index(10000)]
        v_28k = vals[steps.index(28000)]
        v_50k = vals[steps.index(50000)]
        v_64k = vals[steps.index(64000)]
        print(
            f"    {name:26s} | null={null_m:.3f} | @10k={v_10k:.3f} @28k={v_28k:.3f} @50k={v_50k:.3f} @64k={v_64k:.3f} | "
            f"t50={t50} t75={t75} t90={t90}"
        )
        band_summary[name] = {
            "null_cka": round(null_m, 4),
            "at_10k": round(v_10k, 4), "at_28k": round(v_28k, 4),
            "at_50k": round(v_50k, 4), "at_64k": round(v_64k, 4),
            "t50": t50, "t75": t75, "t90": t90,
        }

    print("\n  [B] Cross-Validated Held-Out O(64) Procrustes R^2 (159 unseen concepts):")
    cv_summary = {}
    for name, vals in cv_r2_n4.items():
        null_m = float(np.mean(null_cv_r2[name]))
        t50 = find_lockin_step(steps, vals, 0.50)
        t75 = find_lockin_step(steps, vals, 0.75)
        t90 = find_lockin_step(steps, vals, 0.90)
        print(
            f"    {name:26s} | null={null_m:+.3f} | @10k={vals[steps.index(10000)]:+.3f} @28k={vals[steps.index(28000)]:+.3f} "
            f"@50k={vals[steps.index(50000)]:+.3f} @64k={vals[steps.index(64000)]:+.3f} @71k={vals[-1]:+.3f} | "
            f"t50={t50} t75={t75} t90={t90}"
        )
        cv_summary[name] = {
            "null_r2": round(null_m, 4),
            "at_10k": round(vals[steps.index(10000)], 4),
            "at_28k": round(vals[steps.index(28000)], 4),
            "at_50k": round(vals[steps.index(50000)], 4),
            "at_64k": round(vals[steps.index(64000)], 4),
            "at_71k": round(vals[-1], 4),
            "t50": t50, "t75": t75, "t90": t90,
        }

    # Global CKA, Adjacent Self-CKA, RankMe, Participation Ratio
    cka_to_final = [linear_cka(X, X_ref) for X in X_n4]
    cka_adj = [1.0] + [linear_cka(X_n4[i - 1], X_n4[i]) for i in range(1, T)]
    rankme_n4 = [rankme(X) for X in X_n4]
    pr_n4 = [participation_ratio(X) for X in X_n4]
    rankme_pre = [rankme(X) for X in X_pre]

    # ── TEST 2: Intrinsic Relational Impulse Maps & Per-Art Curriculum Localization ──
    print("\n=== TEST 2: INTRINSIC RELATIONAL IMPULSE MAPS & CURRICULUM LOCALIZATION ===")
    # Cosine similarity matrix S(t) = norm(H) @ norm(H)^T (zero rotation params!)
    S_mats = []
    for i in main_indices:
        H = h_n4_all[i].astype(np.float64)
        Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)
        S_mats.append(Hn @ Hn.T)

    # Per-concept relational impulse delta_c(t) = ||S(t)[c] - S(t-1)[c]||_2
    rel_impulse = np.zeros((T, C), dtype=np.float64)
    for ti in range(1, T):
        rel_impulse[ti] = np.linalg.norm(S_mats[ti] - S_mats[ti - 1], axis=1)

    # Also compute Band-Specific Incremental Velocity in aligned O(64) basis!
    U_ref64, S_ref64, _ = np.linalg.svd(X_ref, full_matrices=False)
    Z_ref64 = U_ref64[:, :64] * S_ref64[:64]
    Z_al64 = []
    for X in X_n4:
        Ut, St, _ = np.linalg.svd(X, full_matrices=False)
        Zt = Ut[:, :64] * St[:64]
        R, _ = orthogonal_procrustes(Zt, Z_ref64)
        Z_al64.append(Zt @ R)
    Z_al64 = np.stack(Z_al64, axis=0)  # [T, C, 64]

    band_vel_share = {name: np.zeros(T) for name, _, i1, _ in BANDS if i1 <= 64}
    band_vel_abs = {name: np.zeros(T) for name, _, i1, _ in BANDS if i1 <= 64}
    for ti in range(1, T):
        dZ = Z_al64[ti] - Z_al64[ti - 1]
        tot_sq = float(np.sum(dZ ** 2)) + 1e-12
        for name, i0, i1, _ in BANDS:
            if i1 <= 64:
                bsq = float(np.sum(dZ[:, i0:i1] ** 2))
                band_vel_share[name][ti] = bsq / tot_sq
                band_vel_abs[name][ti] = math.sqrt(bsq)

    # Compare velocity share early (1k..15k) vs mid (16k..40k) vs late (41k..71k)
    print("  Spectral Band Motion Share (||dZ_band||^2 / ||dZ_total||^2):")
    for label, s_lo, s_hi in [("Early (2k-15k)", 2000, 15000), ("Mid (16k-40k)", 16000, 40000), ("Late (41k-71k)", 41000, 71000)]:
        idxs = [ti for ti, s in enumerate(steps) if s_lo <= s <= s_hi]
        parts = [f"{name.split()[1]}={100*band_vel_share[name][idxs].mean():.1f}%" for name in band_vel_share]
        print(f"    {label:16s}: " + " | ".join(parts))

    # Per-Art concept NLL & impulse across major curriculum windows!
    nll_main_n4 = nll_n4_all[main_indices]  # [T, C]
    nll_main_n1 = nll_n1_all[main_indices]  # [T, C]
    art_nll = np.array([[nll_main_n4[ti, art_idx == a].mean() for a in range(7)] for ti in range(T)])  # [T, 7]
    art_nll_n1 = np.array([[nll_main_n1[ti, art_idx == a].mean() for a in range(7)] for ti in range(T)])
    art_impulse = np.array([[rel_impulse[ti, art_idx == a].mean() for a in range(7)] for ti in range(T)])

    # Check Curriculum-Window Domain Specificity:
    # For each Art's primary ramp window, compute relative NLL drop & relative impulse vs other 6 Arts!
    print("\n  Curriculum-Stage Domain Specificity (Target Art vs Non-Target Arts NLL Drop):")
    stage_windows = [
        ("Stage B: Logic Ramp",       5000,  10000, 1),
        ("Stage A': Grammar Revisit", 10000, 15000, 0),
        ("Stage C: Rhetoric Ramp",    22000, 28000, 2),
        ("Stage D: Arithmetic Ramp",  39000, 46000, 3),
        ("Stage E: Geometry Ramp",    51000, 57000, 4),
        ("Stage F: Harmonics Ramp",   62000, 68000, 5),
        ("Stage G: Cosmology Ramp",   67000, 71000, 6),
    ]
    stage_spec = []
    for title, s0, s1, target_a in stage_windows:
        i0, i1 = steps.index(s0), steps.index(s1)
        # Drop per Art normalized by each Art's total range (or raw NLL drop)
        drops = art_nll[i0] - art_nll[i1]
        t_drop = float(drops[target_a])
        other_mean = float(np.mean([drops[a] for a in range(7) if a != target_a]))
        rank_of_target = int(1 + np.sum(drops > t_drop))  # 1 = #1 biggest drop out of 7 Arts!
        # Also normalized impulse during window
        imp_win = art_impulse[i0 + 1 : i1 + 1].mean(axis=0)
        imp_ratio = float(imp_win[target_a] / np.mean([imp_win[a] for a in range(7) if a != target_a]))
        print(
            f"    {title:28s} ({s0//1000:2d}k->{s1//1000:2d}k) | target={ART_SHORT[target_a]:10s} "
            f"dNLL={t_drop:+.4f} vs others={other_mean:+.4f} (rank #{rank_of_target}/7) | impulse_ratio={imp_ratio:.2f}x"
        )
        stage_spec.append({
            "stage": title, "s0": s0, "s1": s1, "target_art": ART_SHORT[target_a],
            "target_dnll": round(t_drop, 4), "others_dnll": round(other_mean, 4),
            "dnll_rank": rank_of_target, "impulse_ratio": round(imp_ratio, 3),
        })

    # ── TEST 3: Prerequisite DAG Geodesic Alignment & Parent->Child "Budding" ──
    print("\n=== TEST 3: PREREQUISITE DAG GEODESIC ALIGNMENT & PARENT->CHILD BUDDING ===")
    iu, ju = np.triu_indices(C, k=1)
    valid_mask = dag_dist[iu, ju] > 0
    dag_d_vec = dag_dist[iu[valid_mask], ju[valid_mask]].astype(np.float64)
    same_art_vec = (art_idx[iu[valid_mask]] == art_idx[ju[valid_mask]])
    # Also test WITHIN-ART DAG correlation (controls for trivial Art-clustering!)
    dag_rho_all = []
    dag_rho_within_art = []
    edge_cos_mean = []
    nonedge_cos_mean = []
    # Direct edges (parent -> child) for budding analysis
    edge_pairs = [(e["src"], e["dst"]) for e in edges]
    edge_u = np.array([p[0] for p in edge_pairs])
    edge_v = np.array([p[1] for p in edge_pairs])

    for ti in range(T):
        S_m = S_mats[ti]
        lat_d = 1.0 - S_m[iu[valid_mask], ju[valid_mask]]
        rho_all = float(spearmanr(dag_d_vec, lat_d).statistic)
        rho_wa = float(spearmanr(dag_d_vec[same_art_vec], lat_d[same_art_vec]).statistic)
        dag_rho_all.append(rho_all)
        dag_rho_within_art.append(rho_wa)
        edge_cos_mean.append(float(S_m[edge_u, edge_v].mean()))
        nonedge_cos_mean.append(float(S_m[iu[valid_mask], ju[valid_mask]].mean()))

    print(f"  Spearman(DAG dist, Latent Cosine Dist):")
    for st in [0, 1000, 5000, 10000, 20000, 35000, 50000, 64000, 71000]:
        ti = steps.index(st)
        print(
            f"    step {st:5d} | rho_all={dag_rho_all[ti]:+.4f} | rho_within_art={dag_rho_within_art[ti]:+.4f} | "
            f"direct_edge_cos={edge_cos_mean[ti]:.4f} vs avg_cos={nonedge_cos_mean[ti]:.4f} "
            f"(gap={edge_cos_mean[ti]-nonedge_cos_mean[ti]:+.4f})"
        )

    # Parent->Child Budding in Coarse (PC 1-4) vs Fine (PC 17-64):
    # Measure ratio of fine-band distance to coarse-band distance across direct prerequisite edges!
    bud_coarse = []
    bud_fine = []
    for ti in range(T):
        Z = Z_al64[ti]
        dc = np.linalg.norm(Z[edge_v, :4] - Z[edge_u, :4], axis=1).mean()
        df = np.linalg.norm(Z[edge_v, 16:64] - Z[edge_u, 16:64], axis=1).mean()
        bud_coarse.append(float(dc))
        bud_fine.append(float(df))
    print(f"  Direct Prerequisite Edge Separation (Coarse PC1-4 vs Fine PC17-64):")
    for st in [1000, 10000, 28000, 50000, 71000]:
        ti = steps.index(st)
        print(f"    step {st:5d} | coarse_dist={bud_coarse[ti]:.4f} | fine_dist={bud_fine[ti]:.4f} | fine/coarse={bud_fine[ti]/max(bud_coarse[ti],1e-8):.2f}x")

    # ── TEST 4: Twin-Branch Control (26k & 50k forks) ──
    print("\n=== TEST 4: TWIN-BRANCH FORK CONTROL (1,000-STEP STOCHASTIC DIVERGENCE) ===")
    twin_report = []
    for ti_twin in twin_indices:
        e_twin = catalog[ti_twin]
        st = e_twin["step"]
        # Find main checkpoint at same step
        ti_main = [i for i, e in enumerate(catalog) if (not e["is_twin"]) and e["step"] == st][0]
        Xa = preprocess_cloud(h_n4_all[ti_twin], unit_norm=True)
        Xb = preprocess_cloud(h_n4_all[ti_main], unit_norm=True)
        cka_ab = linear_cka(Xa, Xb)
        b_ab, _ = band_gram_cka_series([Xa], Xb)
        parts = [f"{name.split()[1]}={b_ab[name]['subspace_cka'][0]:.4f}" for name, _, _, _ in BANDS]
        print(f"  Twin Fork @ Step {st:5d} ({e_twin['filename']} vs {catalog[ti_main]['filename']}): Global CKA={cka_ab:.4f} | " + " | ".join(parts))
        twin_report.append({
            "step": st, "global_cka": round(cka_ab, 5),
            "band_cka": {name: round(b_ab[name]["subspace_cka"][0], 5) for name, _, _, _ in BANDS},
        })

    # ── TEST 5: Test-Time Torus Recurrence Micro-Greebling (N = 1 -> 8) ──
    print("\n=== TEST 5: TEST-TIME TORUS RECURRENCE MICRO-GREEBLING (N=1 -> N=8) ===")
    m_steps = data["milestone_steps"].tolist()
    l_passes = data["loop_passes"].tolist()
    h_loop = data["h_loop_mean"]  # [M, P, C, D]
    nll_loop = data["nll_loop"]   # [M, P, C]

    # Analyze final milestone (Step 71,000) across N=1..8 relative to N=8 limit-cycle state!
    mi_fin = m_steps.index(71000)
    X_loop_fin = [preprocess_cloud(h_loop[mi_fin, pi], unit_norm=True) for pi in range(len(l_passes))]
    loop_band_cka, _ = band_gram_cka_series(X_loop_fin, X_loop_fin[-1])
    loop_summary = {}
    for pi, N in enumerate(l_passes):
        ppl = math.exp(float(nll_loop[mi_fin, pi].mean()))
        cka_to_n8 = linear_cka(X_loop_fin[pi], X_loop_fin[-1])
        parts = [f"{name.split()[1]}={loop_band_cka[name]['subspace_cka'][pi]:.4f}" for name, _, _, _ in BANDS]
        print(f"  Step 71k | N={N} | Concept PPL={ppl:6.2f} | Global CKA(N,8)={cka_to_n8:.4f} | " + " | ".join(parts))
        loop_summary[str(N)] = {
            "concept_ppl": round(ppl, 3),
            "cka_to_n8": round(cka_to_n8, 5),
            "band_cka": {name: round(loop_band_cka[name]["subspace_cka"][pi], 5) for name, _, _, _ in BANDS},
        }

    # Check Torus Loop Gain (N=1 -> N=4) by Liberal Art & Developmental Tier at Step 71k!
    print("\n  Step 71k Torus Loop Gain (N=1 -> N=4) by Liberal Art & Developmental Tier:")
    ti_71 = T - 1
    for a in range(7):
        m = art_idx == a
        p1 = math.exp(float(nll_main_n1[ti_71, m].mean()))
        p4 = math.exp(float(nll_main_n4[ti_71, m].mean()))
        print(f"    {ART_SHORT[a]:12s}: N=1 PPL={p1:6.2f} -> N=4 PPL={p4:6.2f} ({100*(p4-p1)/p1:+.2f}%)")
    tiers_order = ["elementary", "middle_school", "high_school", "college_lower", "college_upper"]
    tier_arr = np.array([c["tier"] for c in concepts])
    for tr in tiers_order:
        m = tier_arr == tr
        p1 = math.exp(float(nll_main_n1[ti_71, m].mean()))
        p4 = math.exp(float(nll_main_n4[ti_71, m].mean()))
        print(f"    {tr:14s}: N=1 PPL={p1:6.2f} -> N=4 PPL={p4:6.2f} ({100*(p4-p1)/p1:+.2f}%)")

    # ── Align 3D Viewer Coordinates (Main 72 frames + Step 71k N=1..8 frames) ──
    coords_9d, var_pct = align_for_3d_viewer(X_n4, X_ref, k_align=32)
    # Also align N=1..8 loop passes of Step 71k into the EXACT SAME 32D->9D basis!
    U_ref32, S_ref32, _ = np.linalg.svd(X_ref, full_matrices=False)
    Z_ref32 = U_ref32[:, :32] * S_ref32[:32]
    loop_coords_9d = np.empty((len(l_passes), C, 9), dtype=np.float32)
    for pi, Xl in enumerate(X_loop_fin):
        Ul, Sl, _ = np.linalg.svd(Xl, full_matrices=False)
        Zl = Ul[:, :32] * Sl[:32]
        Rl, _ = orthogonal_procrustes(Zl, Z_ref32)
        loop_coords_9d[pi] = (Zl @ Rl)[:, :9].astype(np.float32)

    # Save full quantitative JSON report
    metrics_out = {
        "steps": steps,
        "var_explained_pct_top10": [round(float(v), 3) for v in var_pct[:10]],
        "band_cka_summary": band_summary,
        "cv_procrustes_summary": cv_summary,
        "band_cka_series": {k: {mk: [round(x, 5) for x in mv] for mk, mv in v.items()} for k, v in band_cka_n4.items()},
        "band_cka_last_series": {k: [round(x, 5) for x in v["subspace_cka"]] for k, v in band_cka_last.items()},
        "band_cka_n1_series": {k: [round(x, 5) for x in v["subspace_cka"]] for k, v in band_cka_n1.items()},
        "cv_procrustes_series": {k: [round(x, 5) for x in v] for k, v in cv_r2_n4.items()},
        "cka_to_final": [round(x, 5) for x in cka_to_final],
        "cka_adjacent": [round(x, 5) for x in cka_adj],
        "rankme_n4": [round(x, 2) for x in rankme_n4],
        "pr_n4": [round(x, 2) for x in pr_n4],
        "rankme_pre": [round(x, 2) for x in rankme_pre],
        "dag_rho_all": [round(x, 5) for x in dag_rho_all],
        "dag_rho_within_art": [round(x, 5) for x in dag_rho_within_art],
        "edge_cos_mean": [round(x, 5) for x in edge_cos_mean],
        "nonedge_cos_mean": [round(x, 5) for x in nonedge_cos_mean],
        "bud_coarse": [round(x, 5) for x in bud_coarse],
        "bud_fine": [round(x, 5) for x in bud_fine],
        "stage_specificity": stage_spec,
        "twin_control": twin_report,
        "test_time_loop": loop_summary,
    }
    json_out = os.path.join(ANALYSIS_DIR, "greebling_metrics.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\nSaved metrics -> {json_out}")

    # ── Generate Publication-Grade 6-Panel Figure ──
    make_publication_figure(
        steps, band_cka_n4, band_cka_null, cv_r2_n4, null_cv_r2,
        band_vel_share, dag_rho_all, dag_rho_within_art,
        art_nll, rankme_n4, pr_n4, l_passes, loop_band_cka,
        coords_9d, art_idx, concepts,
    )

    # ── Generate Self-Contained Interactive 3D Progressive Greebling HTML Viewer ──
    make_3d_viewer_html(
        steps, coords_9d, loop_coords_9d, l_passes, var_pct,
        concepts, edges, rel_impulse, nll_main_n4,
        band_cka_n4, cv_r2_n4, dag_rho_all, rankme_n4, telemetry, main_indices,
    )


def make_publication_figure(
    steps, band_cka_n4, band_cka_null, cv_r2_n4, null_cv_r2,
    band_vel_share, dag_rho_all, dag_rho_within_art,
    art_nll, rankme_n4, pr_n4, l_passes, loop_band_cka,
    coords_9d, art_idx, concepts,
):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 11.5), dpi=160, facecolor="#0b0f17")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.32, wspace=0.26, left=0.055, right=0.975, top=0.90, bottom=0.07)

    s_k = np.array(steps) / 1000.0
    depth_knots = [(16.0, "N=3"), (27.2, "N=4"), (45.6, "N=6"), (68.0, "Tail")]

    def decorate(ax, title, xlabel, ylabel):
        ax.set_facecolor("#111827")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#f8fafc", pad=8)
        ax.set_xlabel(xlabel, fontsize=9.5, color="#cbd5e1")
        ax.set_ylabel(ylabel, fontsize=9.5, color="#cbd5e1")
        ax.grid(True, alpha=0.15, color="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.tick_params(colors="#94a3b8", labelsize=8.5)

    def add_depth_lines(ax):
        yl = ax.get_ylim()
        for xk, lbl in depth_knots:
            ax.axvline(xk, color="#64748b", ls="--", lw=0.9, alpha=0.6)
            ax.text(xk + 0.5, yl[0] + 0.04 * (yl[1] - yl[0]), lbl, color="#94a3b8", fontsize=7.5, rotation=90, va="bottom")

    # Panel A: Zero-Fit Band Subspace CKA (Progressive Greebling Test #1A)
    ax1 = fig.add_subplot(gs[0, 0])
    for name, _, _, col in BANDS:
        vals = band_cka_n4[name]["subspace_cka"]
        null_v = float(np.mean(band_cka_null[name]["subspace_cka"]))
        ax1.plot(s_k, vals, label=name, color=col, lw=2.3)
        ax1.axhline(null_v, color=col, ls=":", lw=0.9, alpha=0.45)
    ax1.set_ylim(-0.02, 1.04)
    decorate(ax1, "A. Zero-Fit Band CKA vs Final (Step 71k)", "Training Step (k)", "Rotation-Invariant Band Subspace CKA")
    add_depth_lines(ax1)
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.6, facecolor="#0f172a")

    # Panel B: Cross-Validated Held-Out O(64) Procrustes R^2 (Test #1B)
    ax2 = fig.add_subplot(gs[0, 1])
    for name, _, i1, col in BANDS:
        if i1 <= 64:
            vals = cv_r2_n4[name]
            ax2.plot(s_k, vals, label=name, color=col, lw=2.3)
    ax2.axhline(0.0, color="#64748b", ls=":", lw=1.0)
    ax2.set_ylim(-0.25, 1.04)
    decorate(ax2, "B. Held-Out O(64) Procrustes R² (159 Unseen Concepts)", "Training Step (k)", "Cross-Validated Band R²")
    add_depth_lines(ax2)
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.6, facecolor="#0f172a")

    # Panel C: Spectral Band Motion Share over Time (Are Fine Greebles Still Moving Late?)
    ax3 = fig.add_subplot(gs[0, 2])
    # Smooth with 3-step moving average (skip step 0->1 warmup jump)
    sm_k = s_k[2:]
    ys = []
    cols = []
    lbls = []
    for name, _, i1, col in BANDS:
        if i1 <= 64:
            arr = band_vel_share[name][2:] * 100.0
            ker = np.ones(3) / 3.0
            arr_s = np.convolve(arr, ker, mode="same")
            arr_s[0], arr_s[-1] = arr[0], arr[-1]
            ys.append(arr_s)
            cols.append(col)
            lbls.append(name)
    ax3.stackplot(sm_k, *ys, labels=lbls, colors=cols, alpha=0.78)
    ax3.set_ylim(0, 100)
    decorate(ax3, "C. Step-to-Step Motion Energy by Spectral Band", "Training Step (k)", "Share of ||ΔZ||² (%)")
    add_depth_lines(ax3)
    ax3.legend(loc="upper right", fontsize=7.8, framealpha=0.7, facecolor="#0f172a")

    # Panel D: DAG Prerequisite Geodesic Alignment + RankMe Plasticity
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(s_k, dag_rho_all, color="#34d399", lw=2.3, label="Spearman ρ (All DAG pairs)")
    ax4.plot(s_k, dag_rho_within_art, color="#38bdf8", lw=2.0, ls="--", label="Spearman ρ (Within-Art DAG)")
    ax4_r = ax4.twinx()
    ax4_r.plot(s_k, rankme_n4, color="#fbbf24", lw=1.8, alpha=0.85, label="RankMe Eff. Dim (right)")
    ax4_r.set_ylabel("Effective Rank (RankMe)", color="#fbbf24", fontsize=9)
    ax4_r.tick_params(colors="#fbbf24", labelsize=8)
    decorate(ax4, "D. K→22 DAG Geodesic Alignment & Effective Rank", "Training Step (k)", "Spearman ρ (DAG vs Latent Dist)")
    add_depth_lines(ax4)
    l1, lb1 = ax4.get_legend_handles_labels()
    l2, lb2 = ax4_r.get_legend_handles_labels()
    ax4.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.6, framealpha=0.65, facecolor="#0f172a")

    # Panel E: Per-Art Concept NLL Curves (Watch Curriculum Waves Carve Each Art!)
    ax5 = fig.add_subplot(gs[1, 1])
    for a in range(7):
        # Skip step 0 (init NLL ~10) so curves 1k..71k are crystal clear
        ax5.plot(s_k[1:], art_nll[1:, a], color=ART_COLORS[a], lw=1.9, label=ART_SHORT[a])
    decorate(ax5, "E. Per-Liberal-Art Concept Mastery (N=4 NLL)", "Training Step (k)", "Mean Concept NLL (nats)")
    add_depth_lines(ax5)
    ax5.legend(loc="upper right", ncol=2, fontsize=7.5, framealpha=0.65, facecolor="#0f172a")

    # Panel F: Test-Time Torus Recurrence Micro-Greebling (Step 71k: N=1 -> N=8)
    ax6 = fig.add_subplot(gs[1, 2])
    for name, _, _, col in BANDS:
        vals = loop_band_cka[name]["subspace_cka"]
        ax6.plot(l_passes, vals, marker="o", ms=5.5, color=col, lw=2.2, label=name)
    ax6.set_xticks(l_passes)
    ax6.set_ylim(0.55, 1.02)
    decorate(ax6, "F. Test-Time Torus Micro-Greebling (Step 71k: N=1→8)", "Torus Recurrence Passes (N)", "Band CKA vs N=8 Limit Cycle")
    ax6.legend(loc="lower right", fontsize=7.8, framealpha=0.65, facecolor="#0f172a")

    fig.suptitle(
        "Braid Toroid-520M Spiral (Step 0 → 71,000): Quantitative Falsification of 'Progressive Greebling'",
        fontsize=15, fontweight="bold", color="#f8fafc", y=0.965,
    )
    out_png = os.path.join(ARTIFACT_DIR, "progressive_greebling_analysis.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved publication figure -> {out_png}")


def make_3d_viewer_html(
    steps, coords_9d, loop_coords_9d, l_passes, var_pct,
    concepts, edges, rel_impulse, nll_main_n4,
    band_cka_n4, cv_r2_n4, dag_rho_all, rankme_n4, telemetry, main_indices,
):
    """Self-contained interactive WebGL-free 3D Canvas viewer (zero external CDN dependency!)."""
    # Select 8 iconic anchor concepts across all 7 Arts + K->22 spine for trajectory ribbons
    anchor_keywords = [
        "Understanding print",
        "Boolean",
        "Persuasive",
        "Prime",
        "Pythagorean",
        "Fourier",
        "Quantum Mechanics",
        "Astrophysics & Cosmology",
        "Transformers",
        "Newton",
    ]
    anchor_ids = []
    for kw in anchor_keywords:
        for c in concepts:
            if kw.lower() in c["name"].lower() and c["idx"] not in anchor_ids:
                anchor_ids.append(c["idx"])
                break
    # Fallback fill if fewer than 8 matched
    for a in range(7):
        if len(anchor_ids) >= 10:
            break
        cands = [c for c in concepts if c["art_idx"] == a and c["idx"] not in anchor_ids]
        if cands:
            cands.sort(key=lambda x: -x["depth"])
            anchor_ids.append(cands[0]["idx"])

    # Normalize each 3D view block (PC 1-3, PC 4-6, PC 7-9) cleanly to [-1, 1] scale using final frame
    def scale_block(arr_main, arr_loop, sl):
        s = float(np.percentile(np.abs(arr_main[-1, :, sl]), 98)) + 1e-6
        return np.round(arr_main[:, :, sl] / s, 3).tolist(), np.round(arr_loop[:, :, sl] / s, 3).tolist()

    m_012, l_012 = scale_block(coords_9d, loop_coords_9d, slice(0, 3))
    m_345, l_345 = scale_block(coords_9d, loop_coords_9d, slice(3, 6))
    m_678, l_678 = scale_block(coords_9d, loop_coords_9d, slice(6, 9))

    # Compact per-frame curriculum & metrics metadata
    frames_meta = []
    for ti, st in enumerate(steps):
        stage_name, max_n, mix_w = get_curriculum_at(st)
        tel = telemetry[main_indices[ti]]
        frames_meta.append({
            "step": st,
            "stage": stage_name,
            "maxN": max_n,
            "mix": [round(x, 3) for x in mix_w],
            "ppl": round(math.exp(float(nll_main_n4[ti].mean())), 2),
            "sigG": round(tel["sig_g_mean"], 3),
            "rho": round(dag_rho_all[ti], 3),
            "rankme": round(rankme_n4[ti], 1),
            "b1": round(band_cka_n4[BANDS[0][0]]["subspace_cka"][ti], 3),
            "b2": round(band_cka_n4[BANDS[1][0]]["subspace_cka"][ti], 3),
            "b3": round(band_cka_n4[BANDS[2][0]]["subspace_cka"][ti], 3),
            "b4": round(band_cka_n4[BANDS[3][0]]["subspace_cka"][ti], 3),
        })

    # Normalize impulse per frame to [0, 1] for glowing velocity coloring
    imp_norm = np.zeros_like(rel_impulse)
    for ti in range(1, len(steps)):
        p95 = float(np.percentile(rel_impulse[ti], 95)) + 1e-8
        imp_norm[ti] = np.clip(rel_impulse[ti] / p95, 0.0, 1.5)

    payload = {
        "arts": ART_SHORT,
        "artColors": ART_COLORS,
        "varPct": [round(float(x), 2) for x in var_pct[:9]],
        "concepts": [
            {
                "i": c["idx"], "n": c["name"], "a": c["art_idx"],
                "t": c["tier"], "d": c["depth"], "s": c["subject"],
            }
            for c in concepts
        ],
        "edges": [[e["src"], e["dst"]] for e in edges],
        "anchors": anchor_ids,
        "frames": frames_meta,
        "loopPasses": l_passes,
        "coords": {"macro": m_012, "meso": m_345, "greeble": m_678},
        "loopCoords": {"macro": l_012, "meso": l_345, "greeble": l_678},
        "impulse": np.round(imp_norm, 2).tolist(),
        "nll": np.round(nll_main_n4, 2).tolist(),
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Braid Toroid-520M — Progressive Greebling 3D Platonic Sculpture</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #070b12; color: #e2e8f0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
    overflow: hidden; height: 100vh; display: flex; flex-direction: column;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 18px; background: #0d1320; border-bottom: 1px solid #1e293b;
  }}
  header h1 {{ font-size: 15px; font-weight: 700; letter-spacing: 0.2px; color: #f8fafc; }}
  header .sub {{ font-size: 12px; color: #94a3b8; margin-top: 2px; }}
  .pills {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .pill {{
    background: #162033; border: 1px solid #2a3b55; color: #cbd5e1;
    padding: 5px 10px; border-radius: 6px; font-size: 11.5px; cursor: pointer; transition: all .15s;
  }}
  .pill:hover {{ border-color: #38bdf8; color: #fff; }}
  .pill.active {{ background: #0ea5e9; border-color: #38bdf8; color: #04101c; font-weight: 700; }}
  main {{ flex: 1; display: flex; position: relative; overflow: hidden; }}
  #canvasWrap {{ flex: 1; position: relative; cursor: grab; }}
  #canvasWrap:active {{ cursor: grabbing; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  #tooltip {{
    position: absolute; pointer-events: none; display: none;
    background: rgba(9, 14, 24, 0.94); border: 1px solid #38bdf8; border-radius: 8px;
    padding: 8px 11px; font-size: 11.5px; max-width: 280px; z-index: 20; box-shadow: 0 8px 24px rgba(0,0,0,0.6);
  }}
  #sidebar {{
    width: 300px; background: #0c121e; border-left: 1px solid #1e293b;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 11px; overflow-y: auto;
  }}
  .card {{ background: #111a2b; border: 1px solid #1f2d45; border-radius: 8px; padding: 10px 12px; }}
  .card h3 {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: #94a3b8; margin-bottom: 7px; }}
  .stat-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .stat {{ background: #0a101c; padding: 6px 8px; border-radius: 6px; border: 1px solid #1a253a; }}
  .stat .k {{ font-size: 10px; color: #64748b; }}
  .stat .v {{ font-size: 14px; font-weight: 700; color: #f8fafc; margin-top: 1px; }}
  .bar-row {{ display: flex; align-items: center; gap: 6px; margin-bottom: 4px; font-size: 11px; }}
  .bar-lbl {{ width: 72px; color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .bar-bg {{ flex: 1; height: 8px; background: #090e18; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.12s; }}
  .bar-val {{ width: 36px; text-align: right; color: #94a3b8; font-variant-numeric: tabular-nums; }}
  footer {{
    background: #0d1320; border-top: 1px solid #1e293b; padding: 10px 18px;
    display: flex; align-items: center; gap: 14px;
  }}
  #playBtn {{
    background: #38bdf8; color: #04101c; border: none; border-radius: 6px;
    padding: 7px 14px; font-weight: 700; font-size: 12px; cursor: pointer; min-width: 72px;
  }}
  #scrubber {{ flex: 1; accent-color: #38bdf8; cursor: pointer; }}
  #stepLabel {{ font-variant-numeric: tabular-nums; font-size: 13px; font-weight: 700; min-width: 195px; text-align: right; color: #f8fafc; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px; font-size: 10.5px; }}
  .leg-item {{ display: flex; align-items: center; gap: 4px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
  .chk {{ display: flex; align-items: center; gap: 6px; font-size: 11.5px; color: #cbd5e1; margin-bottom: 4px; cursor: pointer; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Braid Toroid-520M — 3D "Progressive Greebling" Platonic Sculpture</h1>
    <div class="sub">318 K→22 DAG Concepts · 72 Checkpoints (Step 0 → 71,000) · O(32) Procrustes Aligned</div>
  </div>
  <div class="pills">
    <button class="pill active" data-mode="time">Training Time (0→71k)</button>
    <button class="pill" data-mode="loop">Test-Time Torus (N=1→8)</button>
    <span style="width:8px"></span>
    <button class="pill active" data-band="macro">PC 1–3 Macro</button>
    <button class="pill" data-band="meso">PC 4–6 Meso</button>
    <button class="pill" data-band="greeble">PC 7–9 Greebles</button>
    <span style="width:8px"></span>
    <button class="pill active" data-color="art">Color: 7 Arts</button>
    <button class="pill" data-color="tier">Color: K→22 Tier</button>
    <button class="pill" data-color="impulse">Color: Impulse Glow</button>
  </div>
</header>

<main>
  <div id="canvasWrap">
    <canvas id="c"></canvas>
    <div id="tooltip"></div>
  </div>
  <aside id="sidebar">
    <div class="card">
      <h3>Active Phase & Telemetry</h3>
      <div id="stageBanner" style="font-size:13px;font-weight:700;color:#38bdf8;margin-bottom:8px;">—</div>
      <div class="stat-grid">
        <div class="stat"><div class="k">Concept PPL (N=4)</div><div class="v" id="stPpl">—</div></div>
        <div class="stat"><div class="k">Max Torus Depth</div><div class="v" id="stMaxN">—</div></div>
        <div class="stat"><div class="k">DAG Geodesic ρ</div><div class="v" id="stRho">—</div></div>
        <div class="stat"><div class="k">RankMe Eff. Dim</div><div class="v" id="stRank">—</div></div>
      </div>
    </div>
    <div class="card">
      <h3>Spectral Band Lock-In (Band CKA)</h3>
      <div id="bandBars"></div>
    </div>
    <div class="card">
      <h3>Spiral 7-Art Curriculum Mix</h3>
      <div id="mixBars"></div>
    </div>
    <div class="card">
      <h3>3D Overlays (Drag to Orbit · Scroll Zoom)</h3>
      <label class="chk"><input type="checkbox" id="chkEdges" checked> Prerequisite DAG Edges (489)</label>
      <label class="chk"><input type="checkbox" id="chkRibbons" checked> Anchor Concept Trajectory Ribbons</label>
      <label class="chk"><input type="checkbox" id="chkLabels" checked> Anchor Concept Labels</label>
      <label class="chk"><input type="checkbox" id="chkSpin"> Gentle Auto-Orbit</label>
    </div>
    <div class="card">
      <h3>Legend</h3>
      <div class="legend" id="legendBox"></div>
    </div>
  </aside>
</main>

<footer>
  <button id="playBtn">▶ Play</button>
  <input id="scrubber" type="range" min="0" max="71" value="71">
  <div id="stepLabel">Step 71,000 (88.8%)</div>
</footer>

<script>
const D = {json.dumps(payload, separators=(",", ":"))};

const TIER_COLORS = {{
  elementary: "#38bdf8",
  middle_school: "#34d399",
  high_school: "#fbbf24",
  college_lower: "#fb923c",
  college_upper: "#f43f5e"
}};
const TIER_LABELS = [
  ["elementary", "Elementary (K–5)"],
  ["middle_school", "Middle School (6–8)"],
  ["high_school", "High School (9–12)"],
  ["college_lower", "College Lower"],
  ["college_upper", "College Upper"]
];

let mode = "time";
let band = "macro";
let colorBy = "art";
let frameIdx = D.frames.length - 1;
let playing = false;
let yaw = 0.65, pitch = 0.32, zoom = 1.05;
let dragging = false, lastX = 0, lastY = 0;
let hoverIdx = -1;
let screenPts = [];

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const wrap = document.getElementById("canvasWrap");
const scrubber = document.getElementById("scrubber");
const tooltip = document.getElementById("tooltip");

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  canvas.width = wrap.clientWidth * dpr;
  canvas.height = wrap.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener("resize", resize);
resize();

// Controls
document.querySelectorAll("[data-mode]").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll("[data-mode]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    mode = btn.dataset.mode;
    if (mode === "time") {{
      scrubber.max = D.frames.length - 1;
      frameIdx = D.frames.length - 1;
    }} else {{
      scrubber.max = D.loopPasses.length - 1;
      frameIdx = D.loopPasses.length - 1;
    }}
    scrubber.value = frameIdx;
    updateUI();
  }};
}});
document.querySelectorAll("[data-band]").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll("[data-band]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    band = btn.dataset.band;
  }};
}});
document.querySelectorAll("[data-color]").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll("[data-color]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    colorBy = btn.dataset.color;
    renderLegend();
  }};
}});

scrubber.oninput = () => {{ frameIdx = parseInt(scrubber.value); updateUI(); }};
document.getElementById("playBtn").onclick = () => {{
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "⏸ Pause" : "▶ Play";
  if (playing && frameIdx >= parseInt(scrubber.max)) {{ frameIdx = 0; scrubber.value = 0; }}
}};

wrap.onmousedown = e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }};
window.onmouseup = () => {{ dragging = false; }};
window.onmousemove = e => {{
  if (dragging) {{
    yaw += (e.clientX - lastX) * 0.007;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - lastY) * 0.007));
    lastX = e.clientX; lastY = e.clientY;
  }}
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = -1, bestD = 144;
  for (let i = 0; i < screenPts.length; i++) {{
    const dx = screenPts[i].sx - mx, dy = screenPts[i].sy - my;
    const d2 = dx*dx + dy*dy;
    if (d2 < bestD) {{ bestD = d2; best = i; }}
  }}
  hoverIdx = best;
  if (best >= 0 && mx >= 0 && my >= 0 && mx <= rect.width && my <= rect.height) {{
    const c = D.concepts[best];
    const nllVal = mode === "time" ? D.nll[frameIdx][best] : D.nll[D.frames.length - 1][best];
    tooltip.style.display = "block";
    tooltip.style.left = Math.min(rect.width - 285, mx + 14) + "px";
    tooltip.style.top = Math.max(8, my - 12) + "px";
    tooltip.innerHTML = `<div style="font-weight:700;color:#f8fafc;margin-bottom:3px">${{c.n}}</div>` +
      `<div style="color:${{D.artColors[c.a]}}">${{D.arts[c.a]}} · ${{c.t}} · DAG depth ${{c.d}}</div>` +
      `<div style="color:#94a3b8;margin-top:3px">Subject: ${{c.s}} · NLL: ${{nllVal.toFixed(2)}}</div>`;
  }} else {{
    tooltip.style.display = "none";
  }}
}};
wrap.onwheel = e => {{
  e.preventDefault();
  zoom = Math.max(0.45, Math.min(2.8, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
}};

function renderLegend() {{
  const box = document.getElementById("legendBox");
  if (colorBy === "art") {{
    box.innerHTML = D.arts.map((a, i) => `<div class="leg-item"><span class="dot" style="background:${{D.artColors[i]}}"></span>${{a}}</div>`).join("");
  }} else if (colorBy === "tier") {{
    box.innerHTML = TIER_LABELS.map(([k, l]) => `<div class="leg-item"><span class="dot" style="background:${{TIER_COLORS[k]}}"></span>${{l}}</div>`).join("");
  }} else {{
    box.innerHTML = `<div style="color:#94a3b8;font-size:11px">Dark blue = stationary · Bright amber/white = high relational impulse ||Δs_c|| at active curriculum step</div>`;
  }}
}}

function barRow(lbl, val01, color, txt) {{
  const pct = Math.max(0, Math.min(100, val01 * 100));
  return `<div class="bar-row"><div class="bar-lbl">${{lbl}}</div><div class="bar-bg"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{color}}"></div></div><div class="bar-val">${{txt}}</div></div>`;
}}

function updateUI() {{
  if (mode === "time") {{
    const f = D.frames[frameIdx];
    document.getElementById("stepLabel").textContent = `Step ${{f.step.toLocaleString()}} (${{(f.step/800).toFixed(1)}}%)`;
    document.getElementById("stageBanner").textContent = f.stage;
    document.getElementById("stPpl").textContent = f.ppl.toFixed(2);
    document.getElementById("stMaxN").textContent = `maxN=${{f.maxN}} (σ=${{f.sigG}})`;
    document.getElementById("stRho").textContent = f.rho.toFixed(3);
    document.getElementById("stRank").textContent = f.rankme.toFixed(1);
    document.getElementById("bandBars").innerHTML =
      barRow("PC 1–4", f.b1, "#38bdf8", f.b1.toFixed(2)) +
      barRow("PC 5–16", f.b2, "#a78bfa", f.b2.toFixed(2)) +
      barRow("PC 17–64", f.b3, "#fbbf24", f.b3.toFixed(2)) +
      barRow("PC 65–192", f.b4, "#f87171", f.b4.toFixed(2));
    document.getElementById("mixBars").innerHTML = D.arts.map((a, i) =>
      barRow(a, f.mix[i] / 0.70, D.artColors[i], Math.round(f.mix[i]*100) + "%")
    ).join("");
  }} else {{
    const N = D.loopPasses[frameIdx];
    const f = D.frames[D.frames.length - 1];
    document.getElementById("stepLabel").textContent = `Step 71,000 · Torus N=${{N}} (${{2 + 6*N + 2}} eff. layers)`;
    document.getElementById("stageBanner").textContent = `Test-Time Recurrence Sweep (N = ${{N}} passes)`;
    document.getElementById("stPpl").textContent = f.ppl.toFixed(2);
    document.getElementById("stMaxN").textContent = `N=${{N}}`;
    document.getElementById("stRho").textContent = f.rho.toFixed(3);
    document.getElementById("stRank").textContent = f.rankme.toFixed(1);
  }}
}}

function project(p, W, H) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = p[0] * cy - p[2] * sy;
  const z1 = p[0] * sy + p[2] * cy;
  const y2 = p[1] * cp - z1 * sp;
  const z2 = p[1] * sp + z1 * cp;
  const persp = 3.4 / (3.4 - z2 * 0.75);
  const sc = Math.min(W, H) * 0.34 * zoom * persp;
  return {{ sx: W * 0.5 + x1 * sc, sy: H * 0.5 - y2 * sc, z: z2, persp }};
}}

function ptColor(i) {{
  const c = D.concepts[i];
  if (colorBy === "art") return D.artColors[c.a];
  if (colorBy === "tier") return TIER_COLORS[c.t] || "#cbd5e1";
  const v = mode === "time" ? Math.min(1, D.impulse[frameIdx][i]) : 0.4;
  const r = Math.round(30 + 225 * v);
  const g = Math.round(60 + 170 * Math.pow(v, 1.3));
  const b = Math.round(140 - 90 * v + 110 * Math.pow(v, 3));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

let lastTick = 0;
function draw(ts) {{
  if (document.getElementById("chkSpin").checked && !dragging) yaw += 0.004;
  if (playing && ts - lastTick > (mode === "time" ? 130 : 480)) {{
    lastTick = ts;
    const mx = parseInt(scrubber.max);
    if (frameIdx < mx) {{ frameIdx++; scrubber.value = frameIdx; updateUI(); }}
    else {{ playing = false; document.getElementById("playBtn").textContent = "▶ Play"; }}
  }}

  const W = wrap.clientWidth, H = wrap.clientHeight;
  ctx.fillStyle = "#070b12";
  ctx.fillRect(0, 0, W, H);

  // Subtle 3D axes
  const o = project([0,0,0], W, H);
  const axLabels = band === "macro" ? ["PC1","PC2","PC3"] : band === "meso" ? ["PC4","PC5","PC6"] : ["PC7","PC8","PC9"];
  const axOff = band === "macro" ? 0 : band === "meso" ? 3 : 6;
  [[1.15,0,0],[0,1.15,0],[0,0,1.15]].forEach((vec, ai) => {{
    const ep = project(vec, W, H);
    ctx.strokeStyle = "rgba(148,163,184,0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(o.sx, o.sy); ctx.lineTo(ep.sx, ep.sy); ctx.stroke();
    ctx.fillStyle = "rgba(148,163,184,0.65)";
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText(`${{axLabels[ai]}} (${{D.varPct[axOff+ai]}}%)`, ep.sx + 4, ep.sy);
  }});

  const seq = mode === "time" ? D.coords[band] : D.loopCoords[band];
  const pts3 = seq[frameIdx];
  screenPts = pts3.map(p => project(p, W, H));

  // Prerequisite DAG edges
  if (document.getElementById("chkEdges").checked) {{
    ctx.lineWidth = 0.75;
    for (let ei = 0; ei < D.edges.length; ei++) {{
      const [u, v] = D.edges[ei];
      const pu = screenPts[u], pv = screenPts[v];
      ctx.strokeStyle = "rgba(148,163,184,0.12)";
      ctx.beginPath(); ctx.moveTo(pu.sx, pu.sy); ctx.lineTo(pv.sx, pv.sy); ctx.stroke();
    }}
  }}

  // Trajectory ribbons for anchor concepts
  if (document.getElementById("chkRibbons").checked && frameIdx > 0) {{
    const startT = mode === "time" ? 1 : 0; // skip primordial init jump at frame 0 for clean sculpture curves
    for (const ai of D.anchors) {{
      ctx.strokeStyle = D.artColors[D.concepts[ai].a];
      ctx.globalAlpha = 0.65;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let t = startT; t <= frameIdx; t++) {{
        const sp = project(seq[t][ai], W, H);
        if (t === startT) ctx.moveTo(sp.sx, sp.sy);
        else ctx.lineTo(sp.sx, sp.sy);
      }}
      ctx.stroke();
      ctx.globalAlpha = 1.0;
    }}
  }}

  // Depth-sorted concept spheres
  const order = Array.from({{length: screenPts.length}}, (_, i) => i).sort((a, b) => screenPts[a].z - screenPts[b].z);
  const anchorSet = new Set(D.anchors);
  for (const i of order) {{
    const p = screenPts[i];
    const isA = anchorSet.has(i);
    const isH = i === hoverIdx;
    const rad = (isH ? 7.2 : isA ? 5.2 : 3.2) * Math.max(0.65, Math.min(1.5, p.persp));
    ctx.fillStyle = ptColor(i);
    ctx.globalAlpha = isH || isA ? 1.0 : Math.max(0.35, Math.min(0.95, 0.65 + p.z * 0.25));
    ctx.beginPath(); ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2); ctx.fill();
    if (isA || isH) {{
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = isH ? 2 : 1.1; ctx.stroke();
    }}
  }}
  ctx.globalAlpha = 1.0;

  // Anchor labels
  if (document.getElementById("chkLabels").checked) {{
    ctx.font = "600 10.5px Inter, sans-serif";
    for (const ai of D.anchors) {{
      const p = screenPts[ai];
      const lbl = D.concepts[ai].n.split(":")[0].slice(0, 26);
      ctx.fillStyle = "rgba(7,11,18,0.75)";
      const tw = ctx.measureText(lbl).width;
      ctx.fillRect(p.sx + 7, p.sy - 9, tw + 6, 14);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(lbl, p.sx + 10, p.sy + 2);
    }}
  }}

  requestAnimationFrame(draw);
}}

renderLegend();
updateUI();
requestAnimationFrame(draw);
</script>
</body>
</html>
"""
    out_html = os.path.join(ARTIFACT_DIR, "platonic_greebling_3d.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved interactive 3D viewer -> {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
