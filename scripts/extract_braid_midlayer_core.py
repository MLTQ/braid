#!/usr/bin/env python3
"""
Step 2 of External Platonic Middle-Space Study (Plato's Key):
Extract Braid Toroid-520M's TRUE MIDDLE-LAYER representation — the output of the
6-layer recurrent Toroid Core (`h_core_final`) BEFORE the 2-layer Coda translates
concepts back into SmolLM2 BPE logits!

Streams 20 cleanly spaced milestones (Step 0 -> 71,000) through GPU 1 (RTX 2070 SUPER)
on all 318 K->22 DAG concepts, capturing both `h_core_mean` and `h_core_last` at N=4
(plus `h_core_pass1` at N=1 for mid-layer loop comparison).
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, "/home/m/Code/Braid/scripts")
import extract_platonic_trajectories as ept

CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
OUT_DIR = "/run/media/m/Akashic/ML/Braid/analysis/platos_key"

MILESTONE_STEPS = [
    0, 1000, 2000, 3000, 5000, 8000, 10000, 13000, 16000, 20000,
    24000, 28000, 34000, 40000, 46000, 52000, 58000, 64000, 68000, 71000,
]


@torch.no_grad()
def forward_toroid_core_only(x_ids, w, cos, sin, n_passes=4):
    """Run Embed -> 2L Prelude -> 6L Core x n_passes (STOP BEFORE CODA!)."""
    device = x_ids.device
    h = F.embedding(x_ids, w["embed_tokens.weight"])
    for i in range(ept.PRE_L):
        h = ept.run_layer(h, w, i, cos, sin)
    x0 = h

    for j in range(ept.CORE_L):
        h = ept.run_layer(h, w, ept.PRE_L + j, cos, sin)
    h0 = h

    if n_passes >= 2:
        dt = 1.0 / float(n_passes - 1)
        h_prev = h0
        bh, bx, bw = w["torus.nat.beta_h"], w["torus.nat.beta_x"], w["torus.nat.bridge_w"]
        pp, gb, gp = w["torus.nat.phase_proj"], w["torus.nat.gate_base"], w["torus.nat.gate_phase"]
        for p in range(1, n_passes):
            phi = ept.phase_basis(min(1.0, float(p) * dt), device)
            alpha = dt * torch.sigmoid(gb + torch.mv(gp, phi))
            pvec = torch.mv(pp, phi)
            h_in = ept.torus_inject(h_prev, x0, bh, bx, bw, pvec)
            hc = h_in
            for j in range(ept.CORE_L):
                hc = ept.run_layer(hc, w, ept.PRE_L + j, cos, sin)
            h_prev = ept.leaky_blend(h_prev, hc, alpha)
        return h_prev, h0
    return h0, h0


@torch.no_grad()
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda:1")  # RTX 2070 SUPER (leaves RTX 4090 untouched!)
    print(f"Extracting Braid Toroid-520M MID-LAYER CORE keys on {device}: {torch.cuda.get_device_name(device)}", flush=True)

    bank = json.load(open(CONCEPTS_PATH, "r", encoding="utf-8"))
    concepts = bank["concepts"]
    C = len(concepts)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)
    enc = [tok.encode(c["prompt"], add_special_tokens=False)[:64] for c in concepts]
    lens = np.array([len(e) for e in enc], dtype=np.int32)
    smax = int(lens.max())
    x_mat = np.zeros((C, smax), dtype=np.int64)
    for i, e in enumerate(enc):
        x_mat[i, : len(e)] = e

    x_gpu = torch.from_numpy(x_mat).to(device)
    l_gpu = torch.from_numpy(lens).to(device)
    pos_grid = torch.arange(smax, device=device)[None, :]
    cos, sin = ept.precompute_rope(smax + 8, device)

    catalog = ept.build_checkpoint_catalog(ept.CKPT_DIR)
    selected = [e for e in catalog if (not e["is_twin"]) and e["step"] in MILESTONE_STEPS]
    assert len(selected) == len(MILESTONE_STEPS), f"Matched {len(selected)}/{len(MILESTONE_STEPS)}"
    M = len(selected)

    h_core_n4_mean = np.empty((M, C, ept.D), dtype=np.float16)
    h_core_n4_last = np.empty((M, C, ept.D), dtype=np.float16)
    h_core_n1_mean = np.empty((M, C, ept.D), dtype=np.float16)

    t0 = time.time()
    for mi, entry in enumerate(selected):
        tc = time.time()
        w = ept.load_weights(entry["path"], device)
        for b0 in range(0, C, 32):
            b1 = min(C, b0 + 32)
            xb, lb = x_gpu[b0:b1], l_gpu[b0:b1]
            mask = (pos_grid < lb[:, None]).unsqueeze(-1).float()
            denom = lb.float().unsqueeze(-1)
            last_idx = (lb - 1).view(-1, 1, 1).expand(-1, 1, ept.D)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                h4, h1 = forward_toroid_core_only(xb, w, cos, sin, n_passes=4)
            h_core_n4_mean[mi, b0:b1] = ((h4.float() * mask).sum(1) / denom).to(torch.float16).cpu().numpy()
            h_core_n4_last[mi, b0:b1] = h4.gather(1, last_idx).squeeze(1).to(torch.float16).cpu().numpy()
            h_core_n1_mean[mi, b0:b1] = ((h1.float() * mask).sum(1) / denom).to(torch.float16).cpu().numpy()
        del w
        torch.cuda.empty_cache()
        if (mi + 1) % 4 == 0 or mi in (0, M - 1):
            print(f"  [{mi+1:2d}/{M}] step={entry['step']:5d} ({entry['filename']}) | {time.time()-tc:.1f}s (tot {time.time()-t0:.1f}s)", flush=True)

    out_npz = os.path.join(OUT_DIR, "braid_500m_midlayer_core.npz")
    np.savez(
        out_npz,
        steps=np.array([e["step"] for e in selected], dtype=np.int32),
        h_core_n4_mean=h_core_n4_mean,
        h_core_n4_last=h_core_n4_last,
        h_core_n1_mean=h_core_n1_mean,
    )
    print(f"DONE! Saved {out_npz} ({os.path.getsize(out_npz)/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
