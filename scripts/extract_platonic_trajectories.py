#!/usr/bin/env python3
"""
Exact PyTorch BF16 CUDA Toroid-v2 Forward Extractor for Braid 520M
"Progressive Greebling" & Platonic Representation Trajectory Investigation.

Matches `braid_pretrain.cpp` / `braid_toroid_jax_tpu.py` Toroid v2 math:
  - D=2048, Hq=16, Hkv=4, Dh=128, FFN=5120, pre=2, core=6, coda=2
  - Per-head QK-RMSNorm + half-split RoPE (theta=500000) + GQA causal SDPA
  - Torus v2 Euler-scaled leaky-blend recurrence (phase_dim=16)

Modes:
  --verify-ppl    : Verify bit-level PPL parity vs Colab logged Step 71k eval
  --extract-all   : Stream all 74 checkpoints through RTX 4090 (~60-90s total)
"""
import argparse, glob, json, math, os, re, struct, time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

CKPT_DIR = "/run/media/m/Akashic/ML/Braid/toroid-500m-spiral"
CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
OUT_DIR = "/run/media/m/Akashic/ML/Braid/analysis"

# Toroid-520M exact architecture config
D = 2048
HQ = 16
HKV = 4
DH = 128
PRE_L = 2
CORE_L = 6
CODA_L = 2
NUM_L = PRE_L + CORE_L + CODA_L
PHASE_DIM = 16
ROPE_THETA = 500000.0
NORM_EPS = 1e-5


def precompute_rope(max_seq: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    half = DH // 2
    inv_freq = 1.0 / (ROPE_THETA ** (2.0 * torch.arange(half, dtype=torch.float32, device=device) / float(DH)))
    pos = torch.arange(max_seq, dtype=torch.float32, device=device)
    ang = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(ang)[None, :, None, :]  # [1, S, 1, Dh/2]
    sin = torch.sin(ang)[None, :, None, :]
    return cos, sin


def phase_basis(t_phase: float, device: torch.device) -> torch.Tensor:
    half_p = PHASE_DIM // 2
    m = torch.arange(1, half_p + 1, dtype=torch.float32, device=device)
    ang = math.pi * m * float(t_phase)
    phi = torch.empty((PHASE_DIM,), dtype=torch.float32, device=device)
    phi[0::2] = torch.sin(ang)
    phi[1::2] = torch.cos(ang)
    return phi


def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
    return (xf * inv * w.float()).to(torch.bfloat16)


def qk_norm_rope(
    q: torch.Tensor, k: torch.Tensor,
    q_norm: torch.Tensor, k_norm: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    S = q.shape[1]
    c = cos[:, :S, :, :]
    s = sin[:, :S, :, :]
    def _apply(x, nw):
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
        xn = xf * inv * nw.float()
        half = xn.shape[-1] // 2
        x1, x2 = xn[..., :half], xn[..., half:]
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s
        return torch.cat([r1, r2], dim=-1).to(torch.bfloat16)
    return _apply(q, q_norm), _apply(k, k_norm)


def torus_inject(
    h_prev: torch.Tensor, x0: torch.Tensor,
    beta_h: torch.Tensor, beta_x: torch.Tensor,
    bridge_w: torch.Tensor, phase_vec: torch.Tensor,
) -> torch.Tensor:
    hf = h_prev.float()
    xf = x0.float()
    r_h = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
    r_x = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
    mv = beta_h.float() * (hf * r_h) + beta_x.float() * (xf * r_x)
    r_m = torch.rsqrt(mv.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
    return (mv * r_m * bridge_w.float() + phase_vec).to(torch.bfloat16)


def leaky_blend(h_prev: torch.Tensor, target: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    return ((1.0 - alpha) * h_prev.float() + alpha * target.float()).to(torch.bfloat16)


def load_weights(path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    weights = {}
    with safe_open(path, framework="pt", device=str(device)) as f:
        for k in f.keys():
            t = f.get_tensor(k)
            # Keep 2D projection matrices in BF16 (already stored as BF16), norms/torus gates in F32
            if t.ndim == 2 and k != "torus.nat.phase_proj" and k != "torus.nat.gate_phase":
                weights[k] = t.to(torch.bfloat16)
            else:
                weights[k] = t.to(torch.float32)
    return weights


def run_layer(h: torch.Tensor, w: Dict[str, torch.Tensor], li: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    p = f"layers.{li}."
    B, S, _ = h.shape
    hn = rms_norm(h, w[p + "attn_norm.weight"])
    q = F.linear(hn, w[p + "attn.q_proj.weight"]).view(B, S, HQ, DH)
    k = F.linear(hn, w[p + "attn.k_proj.weight"]).view(B, S, HKV, DH)
    v = F.linear(hn, w[p + "attn.v_proj.weight"]).view(B, S, HKV, DH)
    q, k = qk_norm_rope(q, k, w[p + "attn.q_norm.weight"], w[p + "attn.k_norm.weight"], cos, sin)
    # SDPA expects [B, H, S, Dh]
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    ao = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, enable_gqa=True)
    ao = ao.transpose(1, 2).contiguous().view(B, S, HQ * DH)
    h = (h.float() + F.linear(ao, w[p + "attn.o_proj.weight"]).float()).to(torch.bfloat16)

    fn = rms_norm(h, w[p + "ffn_norm.weight"])
    g = F.linear(fn, w[p + "ffn.gate_proj.weight"])
    u = F.linear(fn, w[p + "ffn.up_proj.weight"])
    silu = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
    h = (h.float() + F.linear(silu, w[p + "ffn.down_proj.weight"]).float()).to(torch.bfloat16)
    return h


def run_coda_norm(h: torch.Tensor, w: Dict[str, torch.Tensor], cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    for j in range(CODA_L):
        h = run_layer(h, w, PRE_L + CORE_L + j, cos, sin)
    return rms_norm(h, w["norm.weight"])


@torch.no_grad()
def forward_toroid(
    x_ids: torch.Tensor,
    w: Dict[str, torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_passes: int = 4,
    return_intermediates: bool = False,
):
    device = x_ids.device
    h = F.embedding(x_ids, w["embed_tokens.weight"])  # [B, S, D] BF16
    for i in range(PRE_L):
        h = run_layer(h, w, i, cos, sin)
    x0 = h

    for j in range(CORE_L):
        h = run_layer(h, w, PRE_L + j, cos, sin)
    h0 = h

    if n_passes >= 2:
        dt = 1.0 / float(n_passes - 1)
        h_prev = h0
        beta_h = w["torus.nat.beta_h"]
        beta_x = w["torus.nat.beta_x"]
        bridge_w = w["torus.nat.bridge_w"]
        phase_proj = w["torus.nat.phase_proj"]
        gate_base = w["torus.nat.gate_base"]
        gate_phase = w["torus.nat.gate_phase"]
        for p in range(1, n_passes):
            t_phase = max(0.0, min(1.0, float(p) * dt))
            phi = phase_basis(t_phase, device)
            logit = gate_base + torch.mv(gate_phase, phi)
            alpha = dt * torch.sigmoid(logit)
            phase_vec = torch.mv(phase_proj, phi)
            h_in = torus_inject(h_prev, x0, beta_h, beta_x, bridge_w, phase_vec)
            h_core = h_in
            for j in range(CORE_L):
                h_core = run_layer(h_core, w, PRE_L + j, cos, sin)
            h_prev = leaky_blend(h_prev, h_core, alpha)
        h_final = h_prev
    else:
        h_final = h0

    h_norm = run_coda_norm(h_final, w, cos, sin)
    if return_intermediates:
        h_n1_norm = run_coda_norm(h0, w, cos, sin)
        return h_norm, h_n1_norm, x0
    return h_norm


@torch.no_grad()
def compute_sequence_nll(h_norm: torch.Tensor, x_ids: torch.Tensor, lengths: torch.Tensor, embed_w: torch.Tensor) -> torch.Tensor:
    """Exact per-sequence mean cross-entropy over real token pairs (0..L-2 -> 1..L-1)."""
    B, S, _ = h_norm.shape
    logits = F.linear(h_norm[:, :-1, :], embed_w).float()  # [B, S-1, V]
    targets = x_ids[:, 1:]  # [B, S-1]
    tok_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(B, S - 1)
    pos = torch.arange(S - 1, device=h_norm.device)[None, :]
    mask = (pos < (lengths[:, None] - 1)).float()
    return (tok_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def build_checkpoint_catalog(ckpt_dir: str) -> List[dict]:
    """
    Build exact verified chronological catalog of all 74 checkpoints:
      - Handles `model-05.safetensors` typo -> rev index 50 (Step 48,000)
      - Marks the two pre-timeout duplicate leaves (`model-027` @ 26k, `model-052` @ 50k) as `is_twin=True`
      - Exact step numbers verified against Drive timestamps, maxN jumps, & SHA-256 matches!
    """
    entries = []
    for fn in os.listdir(ckpt_dir):
        if not fn.endswith(".safetensors"):
            continue
        if fn == "model-05.safetensors":
            rev_num = 50
        else:
            m = re.match(r"model-(\d+)\.safetensors$", fn)
            if not m:
                continue
            rev_num = int(m.group(1))
        entries.append((rev_num, os.path.join(ckpt_dir, fn), fn))
    entries.sort(key=lambda x: x[0])

    catalog = []
    for rev_num, path, fn in entries:
        # rev_num is 1-indexed matching rev[rev_num - 1]
        if rev_num == 1:
            step = 0        # Pre-restart / initial warmup save (verified via norm & PPL)
            is_twin = False
            branch = "init"
        elif 2 <= rev_num <= 26:
            step = (rev_num - 1) * 1000  # 1,000 .. 25,000
            is_twin = False
            branch = "main"
        elif rev_num == 27:
            step = 26000
            is_twin = True
            branch = "twin_26k_s1"
        elif 28 <= rev_num <= 51:
            step = (rev_num - 2) * 1000  # 26,000 .. 49,000 (rev 50 = 48,000)
            is_twin = False
            branch = "main"
        elif rev_num == 52:
            step = 50000
            is_twin = True
            branch = "twin_50k_s2"
        else:
            step = (rev_num - 3) * 1000  # 50,000 .. 71,000 (rev 67=64k, rev 71=68k, rev 74=71k)
            is_twin = False
            branch = "main"
        catalog.append({
            "rev_num": rev_num,
            "filename": fn,
            "path": path,
            "step": step,
            "tokens_seen": step * 65536,
            "progress": round(step / 80000.0, 5),
            "is_twin": is_twin,
            "branch": branch,
        })
    return catalog


def read_btok_slice(path: str, n_tokens: int) -> np.ndarray:
    with open(path, "rb") as f:
        hdr = f.read(64)
        magic, ver, vocab, dtype, count = struct.unpack("<IIIIQ", hdr[:24])
        assert magic == 0x4B4F5442, f"Bad btok magic in {path}"
        arr = np.fromfile(f, dtype=np.uint16, count=min(n_tokens, count))
    return arr


@torch.no_grad()
def verify_ppl(device: torch.device, val_path: str):
    print(f"=== VERIFYING PYTORCH TOROID-V2 PARITY ON {device} ===")
    cos, sin = precompute_rope(1024, device)
    toks = read_btok_slice(val_path, 65536 + 1024)
    B, S = 8, 1024
    n_batches = 8  # 65,536 tokens matching Colab eval slice (8 * 8 * 1024 = 65,536!)
    # Wait: check braid_pretrain.cpp eval slice: 8 batches of B=8 x S=1024 = 65,536 tokens
    batches = []
    for bi in range(n_batches):
        base = bi * B * S
        x = np.stack([toks[base + b * S : base + (b + 1) * S] for b in range(B)]).astype(np.int64)
        y = np.stack([toks[base + b * S + 1 : base + (b + 1) * S + 1] for b in range(B)]).astype(np.int64)
        batches.append((torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)))

    for fn, expected in [
        ("model-074.safetensors", "Colab Step 71k: N=1: 18.70 | N=2: 17.50 | N=4: 17.24 | N=8: 17.25"),
        ("model-001.safetensors", "Check Step 0 / early init"),
        ("model-002.safetensors", "Check Step 1,000"),
    ]:
        path = os.path.join(CKPT_DIR, fn)
        t0 = time.time()
        w = load_weights(path, device)
        ppls = {}
        passes_to_test = [1, 2, 4, 8] if "074" in fn else [1, 2, 4]
        for N in passes_to_test:
            loss_sum = 0.0
            for xb, yb in batches:
                hn = forward_toroid(xb, w, cos, sin, n_passes=N)
                logits = F.linear(hn, w["embed_tokens.weight"]).float()
                loss_sum += F.cross_entropy(logits.view(-1, logits.shape[-1]), yb.view(-1)).item()
            ppls[N] = math.exp(loss_sum / len(batches))
        s = " | ".join(f"N={k}: {v:.2f}" for k, v in ppls.items())
        print(f"  {fn:22s} ({time.time()-t0:.1f}s): {s}")
        print(f"    Reference -> {expected}")
        del w
        torch.cuda.empty_cache()


@torch.no_grad()
def extract_all(device: torch.device, batch_size: int = 64):
    os.makedirs(OUT_DIR, exist_ok=True)
    bank = json.load(open(CONCEPTS_PATH, "r", encoding="utf-8"))
    concepts = bank["concepts"]
    C = len(concepts)

    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)
    encoded = [tok.encode(c["prompt"], add_special_tokens=False)[:64] for c in concepts]
    lengths = np.array([len(e) for e in encoded], dtype=np.int32)
    S_max = int(lengths.max())
    # Pad right with eos=0 (causally invisible to all real tokens 0..L-1!)
    x_mat = np.zeros((C, S_max), dtype=np.int64)
    for i, e in enumerate(encoded):
        x_mat[i, : len(e)] = e
    print(f"Tokenized {C} concepts: length min={lengths.min()}, median={int(np.median(lengths))}, max={S_max}")

    x_gpu = torch.from_numpy(x_mat).to(device)
    len_gpu = torch.from_numpy(lengths).to(device)
    cos, sin = precompute_rope(S_max + 8, device)

    catalog = build_checkpoint_catalog(CKPT_DIR)
    T = len(catalog)
    print(f"Catalog ready: {T} checkpoints ({sum(not c['is_twin'] for c in catalog)} main + {sum(c['is_twin'] for c in catalog)} twin forks)")

    # Allocate compact host arrays
    h_n4_mean = np.empty((T, C, D), dtype=np.float16)
    h_n4_last = np.empty((T, C, D), dtype=np.float16)
    h_n1_mean = np.empty((T, C, D), dtype=np.float16)
    h_pre_mean = np.empty((T, C, D), dtype=np.float16)
    nll_n4 = np.empty((T, C), dtype=np.float32)
    nll_n1 = np.empty((T, C), dtype=np.float32)
    telemetry = []

    # Test-time torus loop sweep on 10 milestone checkpoints (N = 1, 2, 3, 4, 6, 8)
    loop_milestones_rev = [2, 6, 11, 17, 29, 41, 53, 67, 71, 74]  # Steps 1k, 5k, 10k, 16k, 27k/28k, 40k, 50k, 64k, 68k, 71k
    # Refine exact rev_nums for steps [1k, 5k, 10k, 16k, 28k, 40k, 50k, 64k, 68k, 71k]:
    milestone_steps = [1000, 5000, 10000, 16000, 28000, 40000, 50000, 64000, 68000, 71000]
    loop_passes = [1, 2, 3, 4, 6, 8]
    loop_revs = {}
    for entry in catalog:
        if (not entry["is_twin"]) and entry["step"] in milestone_steps:
            loop_revs[entry["rev_num"]] = entry["step"]
    M = len(milestone_steps)
    h_loop_mean = np.empty((M, len(loop_passes), C, D), dtype=np.float16)
    nll_loop = np.empty((M, len(loop_passes), C), dtype=np.float32)
    step_to_midx = {st: i for i, st in enumerate(milestone_steps)}

    t_start = time.time()
    pos_grid = torch.arange(S_max, device=device)[None, :]

    for ti, entry in enumerate(catalog):
        tc0 = time.time()
        w = load_weights(entry["path"], device)
        emb_w = w["embed_tokens.weight"]

        # Record torus gate telemetry at N=4 (t_phase = 1/3, 2/3, 1.0)
        gb = w["torus.nat.gate_base"]
        gp = w["torus.nat.gate_phase"]
        sigs = []
        for p in (1, 2, 3):
            phi = phase_basis(p / 3.0, device)
            sigs.append(torch.sigmoid(gb + torch.mv(gp, phi)))
        sig_all = torch.stack(sigs)
        telemetry.append({
            "idx": ti,
            "rev_num": entry["rev_num"],
            "step": entry["step"],
            "is_twin": entry["is_twin"],
            "branch": entry["branch"],
            "sig_g_mean": round(sig_all.mean().item(), 5),
            "sig_g_min": round(sig_all.min().item(), 5),
            "sig_g_max": round(sig_all.max().item(), 5),
            "beta_h_norm": round(w["torus.nat.beta_h"].norm().item(), 4),
            "beta_x_norm": round(w["torus.nat.beta_x"].norm().item(), 4),
            "bridge_w_norm": round(w["torus.nat.bridge_w"].norm().item(), 4),
            "phase_proj_norm": round(w["torus.nat.phase_proj"].norm().item(), 4),
            "embed_norm": round(emb_w.float().norm().item(), 2),
        })

        for b0 in range(0, C, batch_size):
            b1 = min(C, b0 + batch_size)
            xb = x_gpu[b0:b1]
            lb = len_gpu[b0:b1]
            mask = (pos_grid < lb[:, None]).unsqueeze(-1).float()  # [B, S, 1]
            denom = lb.float().unsqueeze(-1)  # [B, 1]
            last_idx = (lb - 1).view(-1, 1, 1).expand(-1, 1, D)

            hn4, hn1, x0 = forward_toroid(xb, w, cos, sin, n_passes=4, return_intermediates=True)
            h_n4_mean[ti, b0:b1] = ((hn4.float() * mask).sum(dim=1) / denom).to(torch.float16).cpu().numpy()
            h_n4_last[ti, b0:b1] = hn4.gather(1, last_idx).squeeze(1).to(torch.float16).cpu().numpy()
            h_n1_mean[ti, b0:b1] = ((hn1.float() * mask).sum(dim=1) / denom).to(torch.float16).cpu().numpy()
            h_pre_mean[ti, b0:b1] = ((x0.float() * mask).sum(dim=1) / denom).to(torch.float16).cpu().numpy()

            nll_n4[ti, b0:b1] = compute_sequence_nll(hn4, xb, lb, emb_w).cpu().numpy()
            nll_n1[ti, b0:b1] = compute_sequence_nll(hn1, xb, lb, emb_w).cpu().numpy()

        # Optional test-time torus loop sweep on milestone steps
        if entry["rev_num"] in loop_revs:
            mi = step_to_midx[loop_revs[entry["rev_num"]]]
            for pi, N in enumerate(loop_passes):
                if N == 1:
                    h_loop_mean[mi, pi] = h_n1_mean[ti]
                    nll_loop[mi, pi] = nll_n1[ti]
                elif N == 4:
                    h_loop_mean[mi, pi] = h_n4_mean[ti]
                    nll_loop[mi, pi] = nll_n4[ti]
                else:
                    for b0 in range(0, C, batch_size):
                        b1 = min(C, b0 + batch_size)
                        xb = x_gpu[b0:b1]
                        lb = len_gpu[b0:b1]
                        mask = (pos_grid < lb[:, None]).unsqueeze(-1).float()
                        denom = lb.float().unsqueeze(-1)
                        hn = forward_toroid(xb, w, cos, sin, n_passes=N)
                        h_loop_mean[mi, pi, b0:b1] = ((hn.float() * mask).sum(dim=1) / denom).to(torch.float16).cpu().numpy()
                        nll_loop[mi, pi, b0:b1] = compute_sequence_nll(hn, xb, lb, emb_w).cpu().numpy()

        del w
        if (ti + 1) % 10 == 0 or ti in (0, 1, T - 1):
            el = time.time() - t_start
            mean_ppl4 = math.exp(float(nll_n4[ti].mean()))
            mean_ppl1 = math.exp(float(nll_n1[ti].mean()))
            print(
                f"  [{ti+1:2d}/{T}] {entry['filename']:22s} step={entry['step']:5d} ({entry['branch']:11s}) | "
                f"concept PPL N1={mean_ppl1:6.2f} -> N4={mean_ppl4:6.2f} | sig(g)={telemetry[-1]['sig_g_mean']:.3f} | "
                f"{time.time()-tc0:.2f}s (tot {el:.1f}s)",
                flush=True,
            )

    npz_path = os.path.join(OUT_DIR, "toroid_500m_trajectories.npz")
    np.savez(
        npz_path,
        h_n4_mean=h_n4_mean,
        h_n4_last=h_n4_last,
        h_n1_mean=h_n1_mean,
        h_pre_mean=h_pre_mean,
        nll_n4=nll_n4,
        nll_n1=nll_n1,
        h_loop_mean=h_loop_mean,
        nll_loop=nll_loop,
        milestone_steps=np.array(milestone_steps, dtype=np.int32),
        loop_passes=np.array(loop_passes, dtype=np.int32),
        token_lengths=lengths,
    )
    meta_path = os.path.join(OUT_DIR, "manifest.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "concepts_path": CONCEPTS_PATH,
            "ckpt_dir": CKPT_DIR,
            "num_checkpoints": T,
            "num_concepts": C,
            "hidden_dim": D,
            "catalog": catalog,
            "telemetry": telemetry,
            "milestone_steps": milestone_steps,
            "loop_passes": loop_passes,
        }, f, indent=2)
    print(f"\nDONE! Saved {npz_path} ({os.path.getsize(npz_path)/1e6:.1f} MB) + {meta_path} in {time.time()-t_start:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0, help="CUDA GPU index (0 = RTX 4090 in PyTorch order)")
    ap.add_argument("--verify-ppl", action="store_true")
    ap.add_argument("--val-path", default="/run/media/m/Lore/braid_pretrain/liberal_arts/val_general.btok")
    ap.add_argument("--extract-all", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    print(f"Using GPU {args.gpu}: {torch.cuda.get_device_name(device)}")
    if args.verify_ppl:
        verify_ppl(device, args.val_path)
    if args.extract_all:
        extract_all(device, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
