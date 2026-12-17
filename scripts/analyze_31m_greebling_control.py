#!/usr/bin/env python3
"""
Decisive 4-Arm 31.48M Causal Control Analysis for 'Progressive Greebling':
Compares 20-step trajectories (step 160 -> 3,200) of:
  1. flat          (constant w_bar, fixed maxN=6)
  2. reverse       (Quadrivium->Trivium + 10% tail, fixed maxN=6)
  3. flat_depth    (constant w_bar + DepthCurr 2->3->4->6)
  4. spiral_depth  (ABABCBCDCDEDEFG Spiral + DepthCurr 2->3->4->6 + 10% tail)

Separates generic neural spectral bias from:
  - Spiral Trivium->Quadrivium curriculum order, AND
  - Toroidal Depth Curriculum (maxN: 2->3->4->6)!
"""
import glob, json, math, os, re, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr
from transformers import AutoTokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUT_ROOT = "/run/media/m/Akashic/ML/Braid/greebling_ab31m"
CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
MC_META_PATH = "/run/media/m/Akashic/ML/Braid/analysis/multicontext_wave_energy_meta.json"
NPZ_500M_PATH = "/run/media/m/Akashic/ML/Braid/analysis/toroid_500m_trajectories.npz"
ARTIFACT_DIR = "/home/m/.gemini/antigravity/brain/58ac4c98-0249-4324-9f82-b8f493b0973b"

ARMS = [
    ("flat",         "Flat-Uniform (maxN=6)",          "#94a3b8", "--"),
    ("reverse",      "Reverse Anti-Curr (maxN=6)",     "#f43f5e", ":"),
    ("flat_depth",   "Flat + DepthCurr (2→6)",         "#fbbf24", "-."),
    ("spiral_depth", "Spiral + DepthCurr (Flagship)",  "#38bdf8", "-"),
]

# 31.48M exact Toroid v2 architecture
D = 384
HQ = 6
HKV = 2
DH = 64
PRE_L = 2
CORE_L = 4
CODA_L = 2
PHASE_DIM = 16
ROPE_THETA = 500000.0
NORM_EPS = 1e-5


def precompute_rope(max_seq, device):
    half = DH // 2
    inv_freq = 1.0 / (ROPE_THETA ** (2.0 * torch.arange(half, dtype=torch.float32, device=device) / float(DH)))
    pos = torch.arange(max_seq, dtype=torch.float32, device=device)
    ang = pos[:, None] * inv_freq[None, :]
    return torch.cos(ang)[None, :, None, :], torch.sin(ang)[None, :, None, :]


def phase_basis(t_phase, device):
    half_p = PHASE_DIM // 2
    m = torch.arange(1, half_p + 1, dtype=torch.float32, device=device)
    ang = math.pi * m * float(t_phase)
    phi = torch.empty((PHASE_DIM,), dtype=torch.float32, device=device)
    phi[0::2] = torch.sin(ang)
    phi[1::2] = torch.cos(ang)
    return phi


def rms_norm(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + NORM_EPS) * w.float()).to(torch.bfloat16)


def qk_norm_rope(q, k, qn, kn, cos, sin):
    S = q.shape[1]
    c, s = cos[:, :S], sin[:, :S]
    def _ap(x, nw):
        xf = x.float()
        xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + NORM_EPS) * nw.float()
        h = xn.shape[-1] // 2
        x1, x2 = xn[..., :h], xn[..., h:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(torch.bfloat16)
    return _ap(q, qn), _ap(k, kn)


def run_layer(h, w, li, cos, sin):
    p = f"layers.{li}."
    B, S, _ = h.shape
    hn = rms_norm(h, w[p + "attn_norm.weight"])
    q = F.linear(hn, w[p + "attn.q_proj.weight"]).view(B, S, HQ, DH)
    k = F.linear(hn, w[p + "attn.k_proj.weight"]).view(B, S, HKV, DH)
    v = F.linear(hn, w[p + "attn.v_proj.weight"]).view(B, S, HKV, DH)
    q, k = qk_norm_rope(q, k, w[p + "attn.q_norm.weight"], w[p + "attn.k_norm.weight"], cos, sin)
    ao = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True)
    ao = ao.transpose(1, 2).contiguous().view(B, S, HQ * DH)
    h = (h.float() + F.linear(ao, w[p + "attn.o_proj.weight"]).float()).to(torch.bfloat16)
    fn = rms_norm(h, w[p + "ffn_norm.weight"])
    g = F.linear(fn, w[p + "ffn.gate_proj.weight"])
    u = F.linear(fn, w[p + "ffn.up_proj.weight"])
    silu = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
    return (h.float() + F.linear(silu, w[p + "ffn.down_proj.weight"]).float()).to(torch.bfloat16)


@torch.no_grad()
def forward_31m(x_ids, w, cos, sin, n_passes=4):
    dev = x_ids.device
    h = F.embedding(x_ids, w["embed_tokens.weight"])
    for i in range(PRE_L):
        h = run_layer(h, w, i, cos, sin)
    x0 = h
    for j in range(CORE_L):
        h = run_layer(h, w, PRE_L + j, cos, sin)
    h_prev = h
    if n_passes >= 2:
        dt = 1.0 / float(n_passes - 1)
        bh, bx, bw = w["torus.nat.beta_h"], w["torus.nat.beta_x"], w["torus.nat.bridge_w"]
        pp, gb, gp = w["torus.nat.phase_proj"], w["torus.nat.gate_base"], w["torus.nat.gate_phase"]
        for p in range(1, n_passes):
            phi = phase_basis(min(1.0, p * dt), dev)
            alpha = dt * torch.sigmoid(gb + torch.mv(gp, phi))
            pvec = torch.mv(pp, phi)
            hf, xf = h_prev.float(), x0.float()
            mv = bh * (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + NORM_EPS)) + bx * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + NORM_EPS))
            h_in = (mv * torch.rsqrt(mv.pow(2).mean(-1, keepdim=True) + NORM_EPS) * bw + pvec).to(torch.bfloat16)
            hc = h_in
            for j in range(CORE_L):
                hc = run_layer(hc, w, PRE_L + j, cos, sin)
            h_prev = ((1.0 - alpha) * h_prev.float() + alpha * hc.float()).to(torch.bfloat16)
    for j in range(CODA_L):
        h_prev = run_layer(h_prev, w, PRE_L + CORE_L + j, cos, sin)
    return rms_norm(h_prev, w["norm.weight"])


@torch.no_grad()
def forward_31m_both(x_ids, w, cos, sin, n_passes=4):
    """Returns BOTH (post_coda_norm, mid_layer_core) in one pass!"""
    dev = x_ids.device
    h = F.embedding(x_ids, w["embed_tokens.weight"])
    for i in range(PRE_L):
        h = run_layer(h, w, i, cos, sin)
    x0 = h
    for j in range(CORE_L):
        h = run_layer(h, w, PRE_L + j, cos, sin)
    h_prev = h
    if n_passes >= 2:
        dt = 1.0 / float(n_passes - 1)
        bh, bx, bw = w["torus.nat.beta_h"], w["torus.nat.beta_x"], w["torus.nat.bridge_w"]
        pp, gb, gp = w["torus.nat.phase_proj"], w["torus.nat.gate_base"], w["torus.nat.gate_phase"]
        for p in range(1, n_passes):
            phi = phase_basis(min(1.0, p * dt), dev)
            alpha = dt * torch.sigmoid(gb + torch.mv(gp, phi))
            pvec = torch.mv(pp, phi)
            hf, xf = h_prev.float(), x0.float()
            mv = bh * (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + NORM_EPS)) + bx * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + NORM_EPS))
            h_in = (mv * torch.rsqrt(mv.pow(2).mean(-1, keepdim=True) + NORM_EPS) * bw + pvec).to(torch.bfloat16)
            hc = h_in
            for j in range(CORE_L):
                hc = run_layer(hc, w, PRE_L + j, cos, sin)
            h_prev = ((1.0 - alpha) * h_prev.float() + alpha * hc.float()).to(torch.bfloat16)
    h_core = h_prev
    for j in range(CODA_L):
        h_prev = run_layer(h_prev, w, PRE_L + CORE_L + j, cos, sin)
    return rms_norm(h_prev, w["norm.weight"]), h_core


def load_w(path, dev):
    w = {}
    with safe_open(path, framework="pt", device=str(dev)) as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if t.ndim == 2 and k not in ("torus.nat.phase_proj", "torus.nat.gate_phase"):
                w[k] = t.to(torch.bfloat16)
            else:
                w[k] = t.to(torch.float32)
    return w


def prep(H):
    X = H.astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    return X - X.mean(axis=0, keepdims=True)


def linear_cka(X, Y):
    Kx, Ky = X @ X.T, Y @ Y.T
    return float(np.sum(Kx * Ky) / max(np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro"), 1e-12))


def rankme(X):
    s = np.linalg.svd(X, compute_uv=False)
    s = s[s > 1e-10]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def cv_procrustes(X_list, X_ref, art_idx, k_dim=64):
    tr, te = [], []
    by_a = {}
    for i, a in enumerate(art_idx): by_a.setdefault(a, []).append(i)
    for a in sorted(by_a):
        for p, idx in enumerate(by_a[a]): (tr if p % 2 == 0 else te).append(idx)
    tr, te = np.array(tr), np.array(te)

    Ur, Sr, _ = np.linalg.svd(X_ref, full_matrices=False)
    Zr = Ur[:, :k_dim] * Sr[:k_dim]
    bands = [("PC1-4", 0, 4), ("PC5-16", 4, 16), ("PC17-64", 16, 64)]
    out = {b[0]: [] for b in bands}
    for X in X_list:
        Ut, St, _ = np.linalg.svd(X, full_matrices=False)
        Zt = Ut[:, :k_dim] * St[:k_dim]
        R, _ = orthogonal_procrustes(Zt[tr], Zr[tr])
        Zp = Zt[te] @ R
        Zt_ref = Zr[te]
        for nm, b0, b1 in bands:
            yt, yp = Zt_ref[:, b0:b1], Zp[:, b0:b1]
            r2 = 1.0 - np.sum((yt - yp) ** 2) / max(np.sum((yt - yt.mean(0, keepdims=True)) ** 2), 1e-12)
            out[nm].append(float(r2))
    return out


@torch.no_grad()
def main():
    dev = torch.device("cuda:0")
    print(f"Analyzing 4-arm 31.48M causal control on {torch.cuda.get_device_name(dev)}...")
    bank = json.load(open(CONCEPTS_PATH))
    concepts = bank["concepts"]
    edges = bank["induced_edges"]
    dag_dist = np.array(bank["dag_dist_matrix"], dtype=np.int32)
    C = len(concepts)
    art_idx = np.array([c["art_idx"] for c in concepts])

    mc_meta = json.load(open(MC_META_PATH))
    wave_items = mc_meta["wave_items"]
    wave_dom = np.array([it["domain_idx"] for it in wave_items])

    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)
    def encode_bank(texts, cap=64):
        enc = [tok.encode(t, add_special_tokens=False)[:cap] for t in texts]
        lens = np.array([len(e) for e in enc], dtype=np.int32)
        smax = int(lens.max())
        x = np.zeros((len(texts), smax), dtype=np.int64)
        for i, e in enumerate(enc): x[i, : len(e)] = e
        return torch.from_numpy(x).to(dev), torch.from_numpy(lens).to(dev), smax

    xc_gpu, lc_gpu, sc_max = encode_bank([c["prompt"] for c in concepts], 64)
    xw_gpu, lw_gpu, sw_max = encode_bank([it["text"] for it in wave_items], 48)
    cos, sin = precompute_rope(max(sc_max, sw_max) + 8, dev)

    def extract_one(w, xg, lg):
        B_tot, S = xg.shape
        pos = torch.arange(S, device=dev)[None, :]
        out_h = np.empty((B_tot, D), dtype=np.float32)
        out_core = np.empty((B_tot, D), dtype=np.float32)
        out_nll = np.empty((B_tot,), dtype=np.float32)
        emb_w = w["embed_tokens.weight"]
        for b0 in range(0, B_tot, 128):
            b1 = min(B_tot, b0 + 128)
            xb, lb = xg[b0:b1], lg[b0:b1]
            mask = (pos < lb[:, None]).unsqueeze(-1).float()
            hn, hcore = forward_31m_both(xb, w, cos, sin, n_passes=4)
            out_h[b0:b1] = ((hn.float() * mask).sum(1) / lb.float().unsqueeze(-1)).cpu().numpy()
            out_core[b0:b1] = ((hcore.float() * mask).sum(1) / lb.float().unsqueeze(-1)).cpu().numpy()
            logits = F.linear(hn[:, :-1], emb_w).float()
            tloss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1), reduction="none").view(b1 - b0, S - 1)
            m2 = (torch.arange(S - 1, device=dev)[None, :] < (lb[:, None] - 1)).float()
            out_nll[b0:b1] = ((tloss * m2).sum(1) / m2.sum(1).clamp(min=1.0)).cpu().numpy()
        return out_h, out_core, out_nll

    # Load 520M Step 71k + External 3-Family Alien Platonic Consensus!
    d500 = np.load(NPZ_500M_PATH)
    X_500m_ref = prep(d500["h_n4_mean"][-1])
    ext_plato = np.load("/run/media/m/Akashic/ML/Braid/analysis/platos_key/external_platonic_consensus.npz")
    Z_plato_ext = ext_plato["Z_plato"].astype(np.float64)
    Up_ext = Z_plato_ext - Z_plato_ext.mean(0, keepdims=True)
    Up_ext /= np.maximum(np.linalg.norm(Up_ext, axis=1, keepdims=True), 1e-8)
    Sp_ext = Up_ext @ Up_ext.T
    np.fill_diagonal(Sp_ext, -2.0)
    nn_ext15 = [set(np.argsort(-Sp_ext[i])[:15].tolist()) for i in range(C)]

    def mnn15_ext(H):
        U = prep(H)
        U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-8)
        S = U @ U.T
        np.fill_diagonal(S, -2.0)
        return float(np.mean([len(set(np.argsort(-S[i])[:15].tolist()).intersection(nn_ext15[i])) / 15.0 for i in range(C)]))

    iu, ju = np.triu_indices(C, k=1)
    vm = dag_dist[iu, ju] > 0
    dag_v = dag_dist[iu[vm], ju[vm]].astype(np.float64)
    same_a = art_idx[iu[vm]] == art_idx[ju[vm]]
    edge_u = np.array([e["src"] for e in edges])
    edge_v = np.array([e["dst"] for e in edges])

    results = {}
    final_X = {}
    for arm_key, arm_lbl, col, ls in ARMS:
        snaps = sorted(glob.glob(os.path.join(OUT_ROOT, arm_key, "snapshots", "step_*.safetensors")))
        steps = [int(re.search(r"step_(\d+)\.safetensors$", s).group(1)) for s in snaps]
        X_list, Xcore_list, Xw_list = [], [], []
        ppl_list, rm_list, avgc_list, edgec_list, rho_wa_list, cka500_list, w_fisher_list = [], [], [], [], [], [], []
        mnn_ext_list, cka_ext_list = [], []

        for sp in snaps:
            w = load_w(sp, dev)
            hc, hcore, nllc = extract_one(w, xc_gpu, lc_gpu)
            hw, _, _ = extract_one(w, xw_gpu, lw_gpu)
            del w
            Xc = prep(hc)
            Xcore = prep(hcore)
            Xw = prep(hw)
            X_list.append(Xc)
            Xcore_list.append(Xcore)
            Xw_list.append(Xw)

            Hn = hc / np.maximum(np.linalg.norm(hc, axis=1, keepdims=True), 1e-8)
            Sm = Hn @ Hn.T
            ppl_list.append(math.exp(float(nllc.mean())))
            rm_list.append(rankme(Xc))
            avgc_list.append(float(Sm[iu[vm], ju[vm]].mean()))
            edgec_list.append(float(Sm[edge_u, edge_v].mean()))
            ld = 1.0 - Sm[iu[vm], ju[vm]]
            rho_wa_list.append(float(spearmanr(dag_v[same_a], ld[same_a]).statistic))
            cka500_list.append(linear_cka(Xc, X_500m_ref))
            mnn_ext_list.append(mnn15_ext(hcore))
            cka_ext_list.append(linear_cka(Xcore, Z_plato_ext))

            # WAVE 6-domain Fisher separation
            cd = np.array([Xw[wave_dom == d].mean(0) for d in range(6)])
            btw = float(np.mean(np.sum(cd ** 2, axis=1)))
            wth = float(np.mean([np.mean(np.sum((Xw[wave_dom == d] - cd[d]) ** 2, axis=1)) for d in range(6)]))
            w_fisher_list.append(btw / max(wth, 1e-9))

        cv = cv_procrustes(X_list, X_list[-1], art_idx, k_dim=64)
        cv_ext = cv_procrustes(Xcore_list, Z_plato_ext, art_idx, k_dim=64)
        final_X[arm_key] = X_list[-1]
        results[arm_key] = {
            "label": arm_lbl,
            "steps": steps,
            "pct": [round(100.0 * s / 3200.0, 1) for s in steps],
            "ppl": [round(x, 2) for x in ppl_list],
            "rankme": [round(x, 2) for x in rm_list],
            "avg_cos": [round(x, 4) for x in avgc_list],
            "edge_cos": [round(x, 4) for x in edgec_list],
            "prereq_margin": [round(e - a, 4) for e, a in zip(edgec_list, avgc_list)],
            "dag_rho_wa": [round(x, 4) for x in rho_wa_list],
            "cka_to_520m": [round(x, 4) for x in cka500_list],
            "mnn15_alien": [round(100.0 * x, 2) for x in mnn_ext_list],
            "cka_alien": [round(x, 4) for x in cka_ext_list],
            "wave_fisher": [round(x, 4) for x in w_fisher_list],
            "cv_r2": {k: [round(x, 4) for x in v] for k, v in cv.items()},
            "cv_ext_r2": {k: [round(x, 4) for x in v] for k, v in cv_ext.items()},
        }
        r = results[arm_key]
        print(
            f"  [{arm_key:12s}] PPL={r['ppl'][-1]:5.2f} | DAG ρ_wa={r['dag_rho_wa'][-1]:.3f} | "
            f"Alien mNN15={r['mnn15_alien'][-1]:4.1f}% | Alien CKA={r['cka_alien'][-1]:.3f} | CKA->520M={r['cka_to_520m'][-1]:.3f} | "
            f"RankMe(25%->50%->100%)={r['rankme'][4]:.1f}->{r['rankme'][9]:.1f}->{r['rankme'][-1]:.1f} | "
            f"AlienPC1-4={r['cv_ext_r2']['PC1-4'][-1]:+.3f} PC17-64={r['cv_ext_r2']['PC17-64'][-1]:+.3f}"
        )

    # Cross-arm final CKA matrix
    print("\n=== CROSS-ARM FINAL PLATONIC CKA MATRIX (Step 3,200) ===")
    cross_cka = {}
    for a1, _, _, _ in ARMS:
        cross_cka[a1] = {}
        row = []
        for a2, _, _, _ in ARMS:
            v = linear_cka(final_X[a1], final_X[a2])
            cross_cka[a1][a2] = round(v, 4)
            row.append(f"{v:.3f}")
        print(f"  {a1:12s}: " + "  ".join(row))

    out_json = os.path.join(OUT_ROOT, "causal_control_31m_results.json")
    with open(out_json, "w") as f:
        json.dump({"arms": results, "cross_cka": cross_cka}, f, indent=2)
    print(f"Saved JSON -> {out_json}")

    # ── Render Publication 6-Panel Side-by-Side Causal Comparison Figure ──
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18.5, 11.2), dpi=165, facecolor="#0b0f17")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.33, wspace=0.25, left=0.055, right=0.97, top=0.90, bottom=0.07)

    def dec(ax, title, xl, yl):
        ax.set_facecolor("#111827")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#f8fafc", pad=8)
        ax.set_xlabel(xl, fontsize=9.5, color="#cbd5e1")
        ax.set_ylabel(yl, fontsize=9.5, color="#cbd5e1")
        ax.grid(True, alpha=0.14, color="#94a3b8")
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.tick_params(colors="#94a3b8", labelsize=8.5)

    # Panel A: PC 1-4 (Macro Shape) Lock-In across all 4 arms
    ax1 = fig.add_subplot(gs[0, 0])
    for k, lbl, col, ls in ARMS:
        r = results[k]
        ax1.plot(r["pct"], r["cv_r2"]["PC1-4"], label=lbl, color=col, ls=ls, lw=2.3)
    ax1.set_ylim(0.15, 1.03)
    dec(ax1, "A. Macro Shape (PC 1–4) Lock-In by Curriculum", "Training Progress (%)", "Held-Out O(64) Procrustes R²")
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.72, facecolor="#0f172a")

    # Panel B: PC 17-64 (Fine Greebles) Lock-In across all 4 arms
    ax2 = fig.add_subplot(gs[0, 1])
    for k, lbl, col, ls in ARMS:
        r = results[k]
        ax2.plot(r["pct"], r["cv_r2"]["PC17-64"], label=lbl, color=col, ls=ls, lw=2.3)
    ax2.axhline(0.0, color="#64748b", ls=":", lw=1.0)
    ax2.set_ylim(-0.3, 1.03)
    dec(ax2, "B. Fine Greebles (PC 17–64) Lock-In by Curriculum", "Training Progress (%)", "Held-Out O(64) Procrustes R²")
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.72, facecolor="#0f172a")

    # Panel C: RankMe Two-Phase Compress -> Re-Expand Test!
    ax3 = fig.add_subplot(gs[0, 2])
    for k, lbl, col, ls in ARMS:
        r = results[k]
        ax3.plot(r["pct"], r["rankme"], label=lbl, color=col, ls=ls, lw=2.3)
    for x, lb in [(18, "N=3"), (36, "N=4"), (67, "N=6")]:
        ax3.axvline(x, color="#64748b", ls="--", lw=0.8, alpha=0.55)
    dec(ax3, "C. Causal Test of 'Compress → Re-Expand' (RankMe)", "Training Progress (%)", "Effective Rank (RankMe)")
    ax3.legend(loc="upper right", fontsize=8, framealpha=0.72, facecolor="#0f172a")

    # Panel D: Zero-Self-Reference PRH Mutual 15-NN Toward Alien Consensus (LFM3+RoBERTa+BGE)
    ax4 = fig.add_subplot(gs[1, 0])
    for k, lbl, col, ls in ARMS:
        r = results[k]
        ax4.plot(r["pct"], r["mnn15_alien"], label=f"{lbl} (→ {r['mnn15_alien'][-1]:.1f}%)", color=col, ls=ls, lw=2.3)
    dec(ax4, "D. Zero-Self-Ref PRH Mutual 15-NN vs Alien Consensus", "Training Progress (%)", "Mutual 15-NN vs LFM3+RoB+BGE (%)")
    ax4.legend(loc="lower right", fontsize=7.8, framealpha=0.72, facecolor="#0f172a")

    # Panel E: Prerequisite Margin Carving (Direct Edge Cos - Avg Cos)
    ax5 = fig.add_subplot(gs[1, 1])
    for k, lbl, col, ls in ARMS:
        r = results[k]
        ax5.plot(r["pct"], r["prereq_margin"], label=f"{lbl} (→ {r['prereq_margin'][-1]:+.3f})", color=col, ls=ls, lw=2.3)
    dec(ax5, "E. Prerequisite Margin Carving (Direct Edge − Avg Cos)", "Training Progress (%)", "Cosine Margin (+)")
    ax5.legend(loc="lower right", fontsize=7.8, framealpha=0.72, facecolor="#0f172a")

    # Panel F: K->22 DAG Geodesic Alignment (Within-Art Spearman rho)
    ax6 = fig.add_subplot(gs[1, 2])
    for k, lbl, col, ls in ARMS:
        r = results[k]
        ax6.plot(r["pct"], r["dag_rho_wa"], label=f"{lbl} (→ {r['dag_rho_wa'][-1]:.3f})", color=col, ls=ls, lw=2.3)
    dec(ax6, "F. Human K→22 DAG Alignment (Within-Art ρ)", "Training Progress (%)", "Spearman ρ (DAG vs Latent Dist)")
    ax6.legend(loc="lower right", fontsize=7.8, framealpha=0.72, facecolor="#0f172a")

    fig.suptitle(
        "4-Arm Zero-Confound 31.48M Causal Control: Spiral+DepthCurr vs Flat+DepthCurr vs Flat vs Reverse",
        fontsize=15, fontweight="bold", color="#f8fafc", y=0.965,
    )
    out_png = os.path.join(ARTIFACT_DIR, "greebling_31m_causal_control.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved figure -> {out_png}")


if __name__ == "__main__":
    main()
