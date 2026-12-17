#!/usr/bin/env python3
"""
Step 1 of External Platonic Middle-Space Study (Plato's Key + PRH 2405.07987):
Build a ZERO-SELF-REFERENCE Canonical External "Platonic Consensus Middle-Space" (Z_Plato)
from THREE completely independent frozen model families cached locally:
  1. LiquidAI/LFM3-1.7B       (Hybrid Liquid/Conv+Attn causal LM — mid-layer residual stream)
  2. roberta-large            (Bidirectional MLM Transformer — layer 12/24 middle layer)
  3. BAAI/bge-small-en-v1.5   (Contrastive semantic encoder — final normalized embedding)

Aligns all three alien families via Generalized Orthogonal Procrustes (Plato's Key closed-form
center + rotation + global scale), verifies pairwise PRH Mutual k-NN & CKA between them,
and exports the consensus external Platonic manifold Z_Plato on all 318 K->22 DAG concepts!
"""
import json, os, time
import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
import transformers.integrations as _ti
import transformers.integrations.accelerate as _tia
import transformers.masking_utils as _tmu
if not hasattr(_ti, "use_kernel_func_from_hub_with_fallback"):
    _ti.use_kernel_func_from_hub_with_fallback = lambda *a, **kw: (lambda fn: fn)
if not hasattr(_tia, "force_accelerate_hooks"):
    _tia.force_accelerate_hooks = lambda *a, **kw: (lambda fn: fn)
if not hasattr(_tmu, "create_recurrent_attention_mask"):
    _tmu.create_recurrent_attention_mask = lambda **kw: kw.get("attention_mask", None)
_orig_ccm = _tmu.create_causal_mask
_orig_cswm = _tmu.create_sliding_window_causal_mask
def _wrap_mask(fn):
    def _w(*a, **kw):
        kw.pop("layer_idx", None)
        return fn(*a, **kw)
    return _w
_tmu.create_causal_mask = _wrap_mask(_orig_ccm)
_tmu.create_sliding_window_causal_mask = _wrap_mask(_orig_cswm)
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
OUT_DIR = "/run/media/m/Akashic/ML/Braid/analysis/platos_key"


def prep_unit_center(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    return X - X.mean(axis=0, keepdims=True)


def mutual_knn(H1: np.ndarray, H2: np.ndarray, k: int = 15) -> float:
    """Exact PRH (Huh et al., 2405.07987) Mutual k-Nearest Neighbor alignment."""
    u1 = H1.astype(np.float64)
    u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-8)
    u2 = H2.astype(np.float64)
    u2 /= np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-8)
    S1 = u1 @ u1.T
    S2 = u2 @ u2.T
    np.fill_diagonal(S1, -1e9)
    np.fill_diagonal(S2, -1e9)
    n1 = np.argsort(-S1, axis=1)[:, :k]
    n2 = np.argsort(-S2, axis=1)[:, :k]
    overlaps = [len(set(n1[i]).intersection(set(n2[i]))) / float(k) for i in range(len(H1))]
    return float(np.mean(overlaps))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Kx, Ky = X @ X.T, Y @ Y.T
    return float(np.sum(Kx * Ky) / max(np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro"), 1e-12))


@torch.no_grad()
def extract_hf_midlayer(model_id: str, prompts, device: str, layer_frac: float = 0.5, batch_size: int = 32, dtype=torch.float32):
    t0 = time.time()
    print(f"\nLoading {model_id} on {device} (dtype={dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cls = AutoModelForCausalLM if "LFM3" in model_id else AutoModel
    model = cls.from_pretrained(
        model_id, local_files_only=True, trust_remote_code=True,
        dtype=dtype,
    ).to(device)
    model.eval()

    all_mean, all_last = [], []
    mid_idx_printed = False
    for b0 in range(0, len(prompts), batch_size):
        batch = prompts[b0 : b0 + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=96, add_special_tokens=True, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states  # tuple of (L+1) tensors [B, S, D]
        n_layers = len(hs) - 1
        li = max(1, min(n_layers, int(round(n_layers * layer_frac))))
        if not mid_idx_printed:
            print(f"  [{model_id}] layers={n_layers}, using hidden_states[{li}] (dim={hs[li].shape[-1]})", flush=True)
            mid_idx_printed = True
        h = hs[li].float()  # [B, S, D]
        mask = enc["attention_mask"].unsqueeze(-1).float()  # [B, S, 1]
        h_mean = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        # Last real non-padding token (Plato's Key final-token position)
        lens = enc["attention_mask"].sum(dim=1) - 1
        h_last = h[torch.arange(len(batch), device=device), lens]
        all_mean.append(h_mean.cpu().numpy())
        all_last.append(h_last.cpu().numpy())

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    H_mean = np.vstack(all_mean).astype(np.float32)
    H_last = np.vstack(all_last).astype(np.float32)
    print(f"  Done {model_id}: shape={H_mean.shape} in {time.time()-t0:.1f}s", flush=True)
    return H_mean, H_last


def generalized_procrustes_consensus(X_dict, k_dim: int = 128, n_iters: int = 8):
    """
    Generalized Orthogonal Procrustes (Plato's Key multi-model chaining consensus):
    Projects each alien model into its top-k_dim SVD space (k_dim=128 < C=318),
    normalizes global Frobenius scale to 1.0, and iteratively aligns all models to
    their shared consensus template Z_consensus!
    """
    names = list(X_dict.keys())
    Z_raw = {}
    for nm in names:
        U, S, _ = np.linalg.svd(X_dict[nm], full_matrices=False)
        Z = U[:, :k_dim] * S[:k_dim]
        Z /= max(np.linalg.norm(Z, "fro"), 1e-9)
        Z_raw[nm] = Z

    # Initialize template with first model (LFM3-1.7B)
    template = Z_raw[names[0]].copy()
    aligned = {}
    for _ in range(n_iters):
        for nm in names:
            R, _ = orthogonal_procrustes(Z_raw[nm], template)
            aligned[nm] = Z_raw[nm] @ R
        template = np.mean([aligned[nm] for nm in names], axis=0)
        template -= template.mean(axis=0, keepdims=True)
        template /= max(np.linalg.norm(template, "fro"), 1e-9)

    # Rotate consensus template into its own canonical PCA principal axes (PC 1..k_dim)
    Uc, Sc, _ = np.linalg.svd(template, full_matrices=False)
    Z_plato = Uc[:, :k_dim] * Sc[:k_dim]
    # Re-align each individual model to canonical Z_plato
    for nm in names:
        R, _ = orthogonal_procrustes(Z_raw[nm], Z_plato)
        aligned[nm] = Z_raw[nm] @ R
    return Z_plato, aligned, Sc


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    bank = json.load(open(CONCEPTS_PATH, "r", encoding="utf-8"))
    concepts = bank["concepts"]
    prompts = [c["prompt"] for c in concepts]
    print(f"Building External 3-Family Platonic Consensus on {len(prompts)} K->22 DAG concepts...")

    def load_or_extract(cache_key, model_id, device, layer_frac, batch_size, dtype):
        cp = os.path.join(OUT_DIR, f"cache_{cache_key}.npz")
        if os.path.exists(cp):
            d = np.load(cp)
            print(f"  [CACHE HIT] {model_id}: {d['mean'].shape}", flush=True)
            return d["mean"], d["last"]
        hm, hl = extract_hf_midlayer(model_id, prompts, device=device, layer_frac=layer_frac, batch_size=batch_size, dtype=dtype)
        np.savez(cp, mean=hm, last=hl)
        return hm, hl

    # 1. roberta-base (125M bidirectional MLM) on CPU float32 (~4s, zero GPU contention!)
    h_rob_mean, h_rob_last = load_or_extract(
        "roberta_base", "roberta-base", device="cpu", layer_frac=0.58, batch_size=32, dtype=torch.float32
    )
    # 2. BAAI/bge-small-en-v1.5 (33M contrastive) on CPU float32 (~2s, zero GPU contention!)
    h_bge_mean, h_bge_last = load_or_extract(
        "bge_small", "BAAI/bge-small-en-v1.5", device="cpu", layer_frac=1.0, batch_size=64, dtype=torch.float32
    )
    # 3. LiquidAI/LFM3-1.7B on CPU float32 (~3 min, native Zen 3 AVX2 FMA!)
    h_lfm_mean, h_lfm_last = load_or_extract(
        "lfm3_1_7b", "LiquidAI/LFM3-1.7B", device="cpu", layer_frac=0.55, batch_size=32, dtype=torch.float32
    )

    models_mean = {
        "LFM3-1.7B": h_lfm_mean,
        "RoBERTa-Base": h_rob_mean,
        "BGE-Small": h_bge_mean,
    }
    X_mean = {k: prep_unit_center(v) for k, v in models_mean.items()}

    print("\n=== INTER-MODEL PLATONIC AGREEMENT (3 COMPLETELY ALIEN FAMILIES!) ===")
    mnames = list(models_mean.keys())
    pair_stats = {}
    for i in range(len(mnames)):
        for j in range(i + 1, len(mnames)):
            a, b = mnames[i], mnames[j]
            m15 = mutual_knn(models_mean[a], models_mean[b], k=15)
            cka = linear_cka(X_mean[a], X_mean[b])
            print(f"  {a:14s} <-> {b:14s} | PRH Mutual 15-NN = {100*m15:5.1f}% | Linear CKA = {cka:.4f}")
            pair_stats[f"{a}_vs_{b}"] = {"mutual_knn_15": round(m15, 4), "cka": round(cka, 4)}

    Z_plato, aligned_dict, S_plato = generalized_procrustes_consensus(X_mean, k_dim=128, n_iters=10)
    print("\n=== AGREEMENT OF EACH ALIEN FAMILY WITH 3-FAMILY PLATONIC CONSENSUS ===")
    for nm in mnames:
        m15 = mutual_knn(models_mean[nm], Z_plato, k=15)
        cka = linear_cka(X_mean[nm], Z_plato)
        print(f"  {nm:14s} <-> Z_Plato | PRH Mutual 15-NN = {100*m15:5.1f}% | Linear CKA = {cka:.4f}")

    # Save everything cleanly
    out_npz = os.path.join(OUT_DIR, "external_platonic_consensus.npz")
    np.savez(
        out_npz,
        Z_plato=Z_plato.astype(np.float32),
        S_plato=S_plato.astype(np.float32),
        h_lfm_mean=h_lfm_mean,
        h_lfm_last=h_lfm_last,
        h_rob_mean=h_rob_mean,
        h_rob_last=h_rob_last,
        h_bge_mean=h_bge_mean,
        h_bge_last=h_bge_last,
        Z_lfm_al=aligned_dict["LFM3-1.7B"].astype(np.float32),
        Z_rob_al=aligned_dict["RoBERTa-Base"].astype(np.float32),
        Z_bge_al=aligned_dict["BGE-Small"].astype(np.float32),
    )
    with open(os.path.join(OUT_DIR, "external_platonic_stats.json"), "w") as f:
        json.dump({"pairwise": pair_stats, "models": mnames, "k_dim": 128}, f, indent=2)
    print(f"\nSAVED External Platonic Consensus -> {out_npz} ({os.path.getsize(out_npz)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
