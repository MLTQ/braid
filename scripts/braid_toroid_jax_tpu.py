#!/usr/bin/env python3
"""
Braid Native Toroid v2 — Pure-JAX TPU v6e-1 / v5e-1 / CPU Trainer & Evaluator.

100% mathematically and checkpoint-compatible with Braid C++/CUDA (`braid_pretrain.cpp`):
  - Exact Toroid v2 architecture: Prelude (preL) + Recurrent Core (coreL x N) + Coda (codaL)
  - Exact QK-RMSNorm + half-split RoPE (theta=500000) + Causal GQA (`dot_product_attention`) + SwiGLU
  - Exact Anchored Input-Injection Bridge (`beta_h, beta_x, bridge_w, phase_proj`)
  - Exact Per-Channel Contractive Leaky Euler Retiming (`alpha_d = dt * sigmoid(gate_base + gate_phase @ phi(t))`)
  - Exact Truncated BPTT (k=3) + Auxiliary Pass-0 Supervision + Toroidal Depth Curriculum
  - Exact Hybrid Muon (5-step BF16 Newton-Schulz, Nesterov 0.95, Moonlight RMS scaling) + AdamW (gates 3x LR)
  - Exact `.btok` memmap dataset + `spiral_500m.json` 7-Art Spiral curriculum + canonical upsampling
  - Exact bidirectional Braid checkpoints: `model.safetensors` (BF16/F32), `config.json`, `braid_meta.json`,
    and `optimizer.bin` (magic `0x54504F43`) — seamlessly loads into local Braid C++/CUDA desktop & CLI!

Designed for Google Colab TPU v6e-1 (Trillium, 32 GB HBM, ~918 BF16 TFLOPS) and TPU v5e-1 (16 GB HBM):
  - Pure JAX + NumPy (zero Flax/Optax/Orbax version fragility)
  - Per-layer `jax.checkpoint` (remat) + chunked LM Head (`lax.scan` + remat) -> ~10 GB HBM for 520.21M @ B=8, S=1024!
  - In-place buffer donation (`donate_argnums`) for microbatch gradient accumulation & Muon+AdamW step
  - Per-pass static JIT (`N in 1..6`) -> zero wasted FLOPs during early DepthCurr stages, zero XLA recompiles
"""
import argparse
import dataclasses
import glob
import json
import math
import mmap
import os
import signal
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import jax
import jax.numpy as jnp

# ── Constants & Binary Formats ────────────────────────────────────────────────

BTOK_MAGIC = 0x4B4F5442
OPT_MAGIC_V2 = 0x54504F43


@dataclasses.dataclass(frozen=True)
class ModelCfg:
    vocab_size: int = 49152
    hidden_size: int = 2048
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 5120
    pre_layers: int = 2
    core_layers: int = 6
    coda_layers: int = 2
    phase_dim: int = 16
    rope_theta: float = 500000.0
    norm_eps: float = 1e-5

    @property
    def num_layers(self) -> int:
        return self.pre_layers + self.core_layers + self.coda_layers


@dataclasses.dataclass(frozen=True)
class ParamSpec:
    name: str
    shape: Tuple[int, ...]
    dtype: str  # "BF16" | "F32"
    weight_decay: bool
    is_gate: bool
    use_muon: bool

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


def build_param_specs(cfg: ModelCfg, enable_muon: bool = True) -> List[ParamSpec]:
    """Exact parameter list & ordering matching `NatModel::initRandom` in braid_pretrain.cpp."""
    V, D, Hq, Hkv, Dh, FFN = (
        cfg.vocab_size, cfg.hidden_size, cfg.num_heads,
        cfg.num_kv_heads, cfg.head_dim, cfg.intermediate_size,
    )
    inner = Hq * Dh
    kv_inner = Hkv * Dh
    specs: List[ParamSpec] = [
        ParamSpec("embed_tokens.weight", (V, D), "BF16", False, False, False),
        ParamSpec("norm.weight", (D,), "BF16", False, False, False),
    ]
    for i in range(cfg.num_layers):
        p = f"layers.{i}."
        specs.extend([
            ParamSpec(p + "attn_norm.weight",    (D,),        "BF16", False, False, False),
            ParamSpec(p + "ffn_norm.weight",     (D,),        "BF16", False, False, False),
            ParamSpec(p + "attn.q_norm.weight",  (Dh,),       "BF16", False, False, False),
            ParamSpec(p + "attn.k_norm.weight",  (Dh,),       "BF16", False, False, False),
            ParamSpec(p + "attn.q_proj.weight",  (inner, D),  "BF16", True,  False, enable_muon),
            ParamSpec(p + "attn.k_proj.weight",  (kv_inner, D), "BF16", True, False, enable_muon),
            ParamSpec(p + "attn.v_proj.weight",  (kv_inner, D), "BF16", True, False, enable_muon),
            ParamSpec(p + "attn.o_proj.weight",  (D, inner),  "BF16", True,  False, enable_muon),
            ParamSpec(p + "ffn.gate_proj.weight", (FFN, D),   "BF16", True,  False, enable_muon),
            ParamSpec(p + "ffn.up_proj.weight",   (FFN, D),   "BF16", True,  False, enable_muon),
            ParamSpec(p + "ffn.down_proj.weight", (D, FFN),   "BF16", True,  False, enable_muon),
        ])
    specs.extend([
        ParamSpec("torus.nat.beta_h",     (D,),              "BF16", False, False, False),
        ParamSpec("torus.nat.beta_x",     (D,),              "BF16", False, False, False),
        ParamSpec("torus.nat.bridge_w",   (D,),              "BF16", False, False, False),
        ParamSpec("torus.nat.phase_proj", (D, cfg.phase_dim), "BF16", True, False, False),
        ParamSpec("torus.nat.gate_base",  (D,),              "F32",  False, True,  False),
        ParamSpec("torus.nat.gate_phase", (D, cfg.phase_dim), "F32", False, True,  False),
    ])
    return specs


def init_params_np(cfg: ModelCfg, specs: List[ParamSpec], seed: int) -> List[np.ndarray]:
    """Exact initialization scales matching `NatModel::initRandom`."""
    rng = np.random.default_rng(seed)
    base_std = 0.02
    eff_l = float(cfg.pre_layers + 4 * cfg.core_layers + cfg.coda_layers)
    res_std = base_std / math.sqrt(2.0 * max(1.0, eff_l))

    out: List[np.ndarray] = []
    for sp in specs:
        nm = sp.name
        if nm.endswith("_norm.weight") or nm == "norm.weight" or nm == "torus.nat.bridge_w":
            arr = np.ones(sp.shape, dtype=np.float32)
        elif nm in ("torus.nat.beta_h", "torus.nat.beta_x"):
            arr = np.full(sp.shape, 0.5, dtype=np.float32)
        elif nm in ("torus.nat.phase_proj", "torus.nat.gate_base", "torus.nat.gate_phase"):
            arr = np.zeros(sp.shape, dtype=np.float32)
        elif nm.endswith("o_proj.weight") or nm.endswith("down_proj.weight"):
            arr = rng.normal(0.0, res_std, size=sp.shape).astype(np.float32)
        else:
            arr = rng.normal(0.0, base_std, size=sp.shape).astype(np.float32)
        out.append(arr)
    return out


# ── Pure-Python/NumPy BF16 SafeTensors I/O & Exact Braid Checkpoints ─────────

def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16 (matches JAX/CUDA BF16 bits)."""
    # Use JAX bfloat16 conversion on host/device or exact numpy RNE
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def write_safetensors(path: str, specs: List[ParamSpec], arrays_f32: Sequence[np.ndarray]) -> None:
    """Atomic Braid-compatible `model.safetensors` writer (exact BF16/F32 dtypes)."""
    header: Dict[str, dict] = {}
    raw_chunks: List[bytes] = []
    offset = 0
    for sp, arr in zip(specs, arrays_f32):
        if sp.dtype == "F32":
            buf = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        else:
            buf = _f32_to_bf16_u16(arr).tobytes()
        end = offset + len(buf)
        header[sp.name] = {
            "dtype": sp.dtype,
            "shape": list(sp.shape),
            "data_offsets": [offset, end],
        }
        raw_chunks.append(buf)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in raw_chunks:
            f.write(ch)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_safetensors(path: str) -> Dict[str, np.ndarray]:
    """Read BF16/F32 tensors from `model.safetensors` into FP32 NumPy arrays."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        out: Dict[str, np.ndarray] = {}
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            dt = info["dtype"]
            shape = tuple(info["shape"])
            beg, end = info["data_offsets"]
            f.seek(data_start + beg)
            raw = f.read(end - beg)
            if dt == "F32":
                out[name] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                out[name] = _bf16_u16_to_f32(u16).copy()
            elif dt == "F16":
                out[name] = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt} for {name}")
        return out


def save_braid_checkpoint(
    out_dir: str,
    run_name: str,
    cfg: ModelCfg,
    specs: List[ParamSpec],
    params_f32: Tuple[jax.Array, ...],
    m_state: Tuple[jax.Array, ...],
    v_state: Tuple[jax.Array, ...],
    step: int,
    tokens_seen: int,
    rng_seed: int,
    save_optim: bool = True,
) -> None:
    """Save 100% Braid C++/CUDA-compatible checkpoint + resumable `optimizer.bin`."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    host_params = [np.asarray(p, dtype=np.float32) for p in params_f32]

    # 1. model.safetensors (exact BF16/F32 keys & shapes)
    write_safetensors(os.path.join(out_dir, "model.safetensors"), specs, host_params)

    # 2. config.json (exact keys expected by BraidEngine::loadModel)
    cfg_json = {
        "architectures": ["BraidToroidV2Native"],
        "torus_arch": "toroid_v2_native",
        "torus_mode": "native",
        "torus_version": 2,
        "torus_passes": 4,
        "torus_start": cfg.pre_layers,
        "torus_end": cfg.pre_layers + cfg.core_layers,
        "torus_phase_dim": cfg.phase_dim,
        "torus_euler_scale": True,
        "hidden_size": cfg.hidden_size,
        "num_layers": cfg.num_layers,
        "num_attention_heads": cfg.num_heads,
        "num_kv_heads": cfg.num_kv_heads,
        "head_dim": cfg.head_dim,
        "intermediate_size": cfg.intermediate_size,
        "vocab_size": cfg.vocab_size,
        "max_position_embeddings": 4096,
        "rope_theta": float(cfg.rope_theta),
        "norm_eps": float(cfg.norm_eps),
        "qk_norm": True,
        "tie_word_embeddings": True,
        "attn_res": False,
        "strand_k": 0,
    }
    tmp_cfg = os.path.join(out_dir, "config.json.tmp")
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(cfg_json, f, indent=2)
    os.replace(tmp_cfg, os.path.join(out_dir, "config.json"))

    # 3. braid_meta.json
    meta_json = {
        "name": run_name,
        "torus_arch": "toroid_v2_native",
        "torus_version": 2,
        "torus_mode": "native",
        "torus_passes": 4,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "rng_seed": int(rng_seed),
        "unique_params": int(sum(sp.numel for sp in specs)),
        "trainer": "braid_toroid_jax_tpu",
    }
    tmp_meta = os.path.join(out_dir, "braid_meta.json.tmp")
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta_json, f, indent=2)
    os.replace(tmp_meta, os.path.join(out_dir, "braid_meta.json"))

    # 4. Exact Braid `optimizer.bin` (v2 format: magic 0x54504F43, Muon skips vState!)
    if save_optim:
        tmp_opt = os.path.join(out_dir, "optimizer.bin.tmp")
        with open(tmp_opt, "wb") as f:
            f.write(struct.pack("<4Q", OPT_MAGIC_V2, int(step), int(tokens_seen), int(rng_seed) & 0xFFFFFFFFFFFFFFFF))
            for sp, hp, m_arr, v_arr in zip(specs, host_params, m_state, v_state):
                np.ascontiguousarray(hp, dtype=np.float32).tofile(f)
                np.ascontiguousarray(np.asarray(m_arr, dtype=np.float32)).tofile(f)
                if not sp.use_muon:
                    np.ascontiguousarray(np.asarray(v_arr, dtype=np.float32)).tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_opt, os.path.join(out_dir, "optimizer.bin"))

    dt = time.time() - t0
    print(f"  [SAVE] Checkpoint saved -> {out_dir} (step={step}, {tokens_seen/1e6:.2f}M tok, {dt:.1f}s)", flush=True)


def load_braid_optimizer_resume(
    out_dir: str,
    specs: List[ParamSpec],
) -> Optional[Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], int, int, int]]:
    """Load exact Braid `optimizer.bin` (supports checkpoints from EITHER JAX TPU or C++/CUDA!)."""
    opt_path = os.path.join(out_dir, "optimizer.bin")
    if not os.path.exists(opt_path):
        return None
    with open(opt_path, "rb") as f:
        hdr_raw = f.read(32)
        if len(hdr_raw) != 32:
            return None
        magic, step, tokens_seen, rng_seed = struct.unpack("<4Q", hdr_raw)
        if magic not in (0x54504F42, OPT_MAGIC_V2):
            return None
        v2_fmt = (magic == OPT_MAGIC_V2)
        params_np: List[np.ndarray] = []
        m_np: List[np.ndarray] = []
        v_np: List[np.ndarray] = []
        for sp in specs:
            n = sp.numel
            w = np.fromfile(f, dtype=np.float32, count=n)
            m = np.fromfile(f, dtype=np.float32, count=n)
            if len(w) != n or len(m) != n:
                return None
            params_np.append(w.reshape(sp.shape))
            m_np.append(m.reshape(sp.shape))
            if (not v2_fmt) or (not sp.use_muon):
                v = np.fromfile(f, dtype=np.float32, count=n)
                if len(v) != n:
                    return None
                v_np.append(np.zeros((0,), dtype=np.float32) if sp.use_muon else v.reshape(sp.shape))
            else:
                v_np.append(np.zeros((0,), dtype=np.float32))
    return params_np, m_np, v_np, int(step), int(tokens_seen), int(rng_seed)


# ── Exact `.btok` Memmap Dataset & 7-Art Spiral Curriculum ───────────────────

class MappedBtok:
    def __init__(self, path: str, tag: str):
        self.path = path
        self.tag = tag
        sz = os.path.getsize(path)
        if sz < 64:
            raise ValueError(f"Truncated btok: {path}")
        with open(path, "rb") as f:
            magic, ver, vocab, dtype, n_toks = struct.unpack("<IIIIQ", f.read(24))
        if magic != BTOK_MAGIC or dtype != 2 or n_toks < 1024:
            raise ValueError(f"Invalid btok header in {path}")
        max_avail = (sz - 64) // 2
        self.num_tokens = int(min(n_toks, max_avail))
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r", offset=64, shape=(self.num_tokens,))


class CurriculumSchedule:
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            root = json.load(f)
        self.name: str = root.get("name", "custom-curriculum")
        self.tracks: List[str] = list(root["tracks"])
        self.canon_upsample: float = max(0.1, float(root.get("canon_upsample", 1.0)))
        knots = []
        for ko in root["knots"]:
            w = [float(x) for x in ko["w"]]
            if len(w) == len(self.tracks):
                knots.append((float(ko.get("p", 0.0)), int(ko.get("max_passes", 0)), w))
        knots.sort(key=lambda x: x[0])
        if not self.tracks or not knots:
            raise ValueError("Curriculum JSON requires non-empty tracks and knots")
        self.knots = knots

    def eval_at(self, prog: float) -> Tuple[List[float], int]:
        p = max(0.0, min(1.0, float(prog)))
        if len(self.knots) == 1 or p <= self.knots[0][0]:
            return list(self.knots[0][2]), self.knots[0][1]
        if p >= self.knots[-1][0]:
            return list(self.knots[-1][2]), self.knots[-1][1]
        seg = 0
        while seg + 1 < len(self.knots) and p > self.knots[seg + 1][0]:
            seg += 1
        p0, mp0, w0 = self.knots[seg]
        p1, _, w1 = self.knots[seg + 1]
        u = max(0.0, min(1.0, (p - p0) / max(1e-9, p1 - p0)))
        w = [(1.0 - u) * a + u * b for a, b in zip(w0, w1)]
        return w, mp0


class BtokDataset:
    def __init__(self, data_dir: str, curriculum_file: str = ""):
        self.train: List[MappedBtok] = []
        self.val: List[MappedBtok] = []
        for path in sorted(glob.glob(os.path.join(data_dir, "*.btok"))):
            fn = os.path.basename(path)
            try:
                sh = MappedBtok(path, fn)
            except ValueError:
                continue
            if fn.startswith("val"):
                self.val.append(sh)
            else:
                self.train.append(sh)
        if not self.train:
            raise RuntimeError(f"No valid training .btok shards found in {data_dir}")

        self.train_tokens = sum(s.num_tokens for s in self.train)
        self.val_tokens = sum(s.num_tokens for s in self.val)
        self.train_cum = np.cumsum([s.num_tokens for s in self.train], dtype=np.int64)

        self.sched: Optional[CurriculumSchedule] = None
        self.sched_shards: List[List[int]] = []
        self.sched_cum: List[np.ndarray] = []
        self.sched_eff: List[float] = []
        self.sched_raw: List[int] = []
        self.sched_canon: List[int] = []

        if curriculum_file:
            sc = CurriculumSchedule(curriculum_file)
            T = len(sc.tracks)
            s_shards: List[List[int]] = [[] for _ in range(T)]
            s_eff = [0.0] * T
            s_cum: List[List[float]] = [[] for _ in range(T)]
            s_raw = [0] * T
            s_canon = [0] * T
            for i, sh in enumerate(self.train):
                for t, tr in enumerate(sc.tracks):
                    is_canon = sh.tag.startswith("canon_" + tr)
                    is_main = sh.tag.startswith(tr)
                    if is_canon or is_main:
                        eff = float(sh.num_tokens) * (sc.canon_upsample if is_canon else 1.0)
                        s_shards[t].append(i)
                        s_eff[t] += eff
                        s_cum[t].append(s_eff[t])
                        s_raw[t] += sh.num_tokens
                        if is_canon:
                            s_canon[t] += sh.num_tokens
                        break
            if sum(1 for r in s_raw if r > 0) < 2:
                raise RuntimeError("Curriculum tracks matched fewer than 2 shard groups in dataDir")
            self.sched = sc
            self.sched_shards = s_shards
            self.sched_eff = s_eff
            self.sched_cum = [np.asarray(c, dtype=np.float64) for c in s_cum]
            self.sched_raw = s_raw
            self.sched_canon = s_canon

    def sample_train_batch(
        self, B: int, S: int, rng: np.random.Generator, track_w: Optional[Sequence[float]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        x = np.empty((B, S), dtype=np.int32)
        y = np.empty((B, S), dtype=np.int32)
        if self.sched is not None and track_w is not None:
            weights = np.asarray(
                [max(0.0, w) if eff > 0.0 else 0.0 for w, eff in zip(track_w, self.sched_eff)],
                dtype=np.float64,
            )
            w_sum = float(weights.sum())
            if w_sum > 1e-12:
                probs = weights / w_sum
                tracks = rng.choice(len(weights), size=B, p=probs)
                for b in range(B):
                    tr = int(tracks[b])
                    r = rng.random() * self.sched_eff[tr]
                    ti = int(np.searchsorted(self.sched_cum[tr], r, side="right"))
                    ti = min(ti, len(self.sched_shards[tr]) - 1)
                    sh = self.train[self.sched_shards[tr][ti]]
                    max_start = max(1, sh.num_tokens - (S + 1))
                    pos = int(rng.integers(0, max_start))
                    sl = sh.tokens[pos : pos + S + 1]
                    x[b] = sl[:-1]
                    y[b] = sl[1:]
                return x, y

        for b in range(B):
            r = int(rng.integers(0, self.train_tokens))
            si = int(np.searchsorted(self.train_cum, r, side="right"))
            si = min(si, len(self.train) - 1)
            sh = self.train[si]
            max_start = max(1, sh.num_tokens - (S + 1))
            pos = int(rng.integers(0, max_start))
            sl = sh.tokens[pos : pos + S + 1]
            x[b] = sl[:-1]
            y[b] = sl[1:]
        return x, y

    @staticmethod
    def get_batch_from_shard(sh: MappedBtok, batch_idx: int, B: int, S: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        stride = B * S
        base = batch_idx * stride
        if base + stride + 1 > sh.num_tokens:
            return None
        x = np.empty((B, S), dtype=np.int32)
        y = np.empty((B, S), dtype=np.int32)
        for b in range(B):
            pos = base + b * S
            sl = sh.tokens[pos : pos + S + 1]
            x[b] = sl[:-1]
            y[b] = sl[1:]
        return x, y

    def get_val_batch(self, batch_idx: int, B: int, S: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        src = self.val[0] if self.val else self.train[0]
        return self.get_batch_from_shard(src, batch_idx, B, S)


# ── Exact Toroid v2 Math in Pure JAX ─────────────────────────────────────────

def _rms_norm(x: jax.Array, w: jax.Array, eps: float) -> jax.Array:
    x_f = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
    return (x_f * inv * w.astype(jnp.float32)).astype(jnp.bfloat16)


def _qk_norm_rope(
    q: jax.Array,
    k: jax.Array,
    q_norm: jax.Array,
    k_norm: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    eps: float,
) -> Tuple[jax.Array, jax.Array]:
    """Exact match to `kQkNormRopeBF16` (per-head RMSNorm + half-split RoPE in F32 -> BF16)."""
    def _apply(x, nw):
        xf = x.astype(jnp.float32)
        inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
        xn = xf * inv * nw.astype(jnp.float32)
        half = xn.shape[-1] // 2
        x1 = xn[..., :half]
        x2 = xn[..., half:]
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        return jnp.concatenate([r1, r2], axis=-1).astype(jnp.bfloat16)
    return _apply(q, q_norm), _apply(k, k_norm)


def _precompute_rope(seq_len: int, head_dim: int, rope_theta: float) -> Tuple[jax.Array, jax.Array]:
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (2.0 * np.arange(half, dtype=np.float32) / float(head_dim)))
    pos = np.arange(seq_len, dtype=np.float32)
    ang = pos[:, None] * inv_freq[None, :]
    cos = jnp.asarray(np.cos(ang), dtype=jnp.float32)[None, :, None, :]
    sin = jnp.asarray(np.sin(ang), dtype=jnp.float32)[None, :, None, :]
    return cos, sin


def _phase_basis_np(t_phase: float, phase_dim: int) -> np.ndarray:
    half_p = phase_dim // 2
    phi = np.empty((phase_dim,), dtype=np.float32)
    for m in range(half_p):
        ang = math.pi * float(m + 1) * t_phase
        phi[2 * m] = math.sin(ang)
        phi[2 * m + 1] = math.cos(ang)
    return phi


def _torus_inject(
    h_prev: jax.Array,
    x0: jax.Array,
    beta_h: jax.Array,
    beta_x: jax.Array,
    bridge_w: jax.Array,
    phase_vec_f32: jax.Array,
    eps: float,
) -> jax.Array:
    """Exact match to `kTorusInjectBF16`."""
    hf = h_prev.astype(jnp.float32)
    xf = x0.astype(jnp.float32)
    r_h = jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + eps)
    r_x = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    mv = beta_h.astype(jnp.float32) * (hf * r_h) + beta_x.astype(jnp.float32) * (xf * r_x)
    r_m = jax.lax.rsqrt(jnp.mean(mv * mv, axis=-1, keepdims=True) + eps)
    out = mv * r_m * bridge_w.astype(jnp.float32) + phase_vec_f32
    return out.astype(jnp.bfloat16)


def _leaky_blend(h_prev: jax.Array, target: jax.Array, alpha_f32: jax.Array) -> jax.Array:
    """Exact match to `kLeakyBlendPerChanBF16`."""
    hp = h_prev.astype(jnp.float32)
    tg = target.astype(jnp.float32)
    return ((1.0 - alpha_f32) * hp + alpha_f32 * tg).astype(jnp.bfloat16)


def _linear_bf16(x_bf16: jax.Array, w_f32: jax.Array) -> jax.Array:
    """x [..., in] @ W.T [in, out] in BF16 with FP32 hardware accumulation on TPU MXU."""
    w_bf16 = w_f32.astype(jnp.bfloat16)
    return jnp.einsum("...i,oi->...o", x_bf16, w_bf16, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _gqa_causal_attention(q: jax.Array, k: jax.Array, v: jax.Array, use_dot_product_attn: bool = True) -> jax.Array:
    """Causal GQA attention: q [B, S, Hq, Dh], k/v [B, S, Hkv, Dh] -> [B, S, Hq, Dh] BF16."""
    if use_dot_product_attn:
        # JAX >= 0.4.30 natively supports GQA (N % K == 0) + TPU Flash/XLA kernel!
        return jax.nn.dot_product_attention(q, k, v, is_causal=True).astype(jnp.bfloat16)
    B, S, Hq, Dh = q.shape
    Hkv = k.shape[2]
    rep = Hq // Hkv
    k_rep = jnp.repeat(k, rep, axis=2)
    v_rep = jnp.repeat(v, rep, axis=2)
    scale = 1.0 / math.sqrt(float(Dh))
    scores = jnp.einsum("bthd,bshd->bhts", q, k_rep, preferred_element_type=jnp.float32) * scale
    mask = jnp.tril(jnp.ones((S, S), dtype=jnp.bool_))
    scores = jnp.where(mask[None, None, :, :], scores, jnp.float32(-1e30))
    probs = jax.nn.softmax(scores, axis=-1).astype(jnp.bfloat16)
    return jnp.einsum("bhts,bshd->bthd", probs, v_rep, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _unpack_layer(params: Tuple[jax.Array, ...], layer_idx: int):
    # Offset 2 (embed, final_norm) + 11 tensors per layer
    b = 2 + layer_idx * 11
    return params[b : b + 11]


def _unpack_torus(params: Tuple[jax.Array, ...], num_layers: int):
    b = 2 + num_layers * 11
    return params[b : b + 6]  # beta_h, beta_x, bridge_w, phase_proj, gate_base, gate_phase


def build_toroid_fns(
    cfg: ModelCfg,
    specs: List[ParamSpec],
    seq_len: int,
    bptt_steps: int,
    chunk_tokens: int = 2048,
    use_remat: bool = True,
    use_dot_product_attn: bool = True,
):
    """Build pure-JAX forward, microstep-grad, eval, and Muon+AdamW update functions."""
    cos, sin = _precompute_rope(seq_len, cfg.head_dim, cfg.rope_theta)
    Hq, Hkv, Dh, D, eps = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.hidden_size, cfg.norm_eps

    def _layer_body(h: jax.Array, lparams: Tuple[jax.Array, ...]) -> jax.Array:
        (attn_norm, ffn_norm, q_norm, k_norm,
         q_proj, k_proj, v_proj, o_proj,
         gate_proj, up_proj, down_proj) = lparams
        B, S, _ = h.shape
        hn = _rms_norm(h, attn_norm, eps)
        q = _linear_bf16(hn, q_proj).reshape(B, S, Hq, Dh)
        k = _linear_bf16(hn, k_proj).reshape(B, S, Hkv, Dh)
        v = _linear_bf16(hn, v_proj).reshape(B, S, Hkv, Dh)
        q, k = _qk_norm_rope(q, k, q_norm, k_norm, cos, sin, eps)
        attn_out = _gqa_causal_attention(q, k, v, use_dot_product_attn=use_dot_product_attn)
        attn_out = attn_out.reshape(B, S, Hq * Dh)
        h = (h.astype(jnp.float32) + _linear_bf16(attn_out, o_proj).astype(jnp.float32)).astype(jnp.bfloat16)

        fn = _rms_norm(h, ffn_norm, eps)
        g = _linear_bf16(fn, gate_proj)
        u = _linear_bf16(fn, up_proj)
        silu = (jax.nn.silu(g.astype(jnp.float32)) * u.astype(jnp.float32)).astype(jnp.bfloat16)
        h = (h.astype(jnp.float32) + _linear_bf16(silu, down_proj).astype(jnp.float32)).astype(jnp.bfloat16)
        return h

    layer_fn = jax.checkpoint(_layer_body) if use_remat else _layer_body

    def _run_coda_and_ce_loss(
        h: jax.Array,
        y_ids: jax.Array,
        params: Tuple[jax.Array, ...],
    ) -> jax.Array:
        for j in range(cfg.coda_layers):
            h = layer_fn(h, _unpack_layer(params, cfg.pre_layers + cfg.core_layers + j))
        embed_w = params[0]
        final_norm = params[1]
        h_norm = _rms_norm(h, final_norm, eps)  # [B, S, D] BF16
        N = h_norm.shape[0] * h_norm.shape[1]
        h_flat = h_norm.reshape(N, D)
        y_flat = y_ids.reshape(N)
        embed_bf16 = embed_w.astype(jnp.bfloat16)

        # Chunked Cross-Entropy via remat-scanned chunks -> <= 0.4 GB logits peak HBM!
        c_size = min(N, chunk_tokens)
        while N % c_size != 0 and c_size > 1:
            c_size //= 2
        n_chunks = N // c_size

        if n_chunks == 1:
            logits = jnp.einsum("td,vd->tv", h_flat, embed_bf16, preferred_element_type=jnp.float32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt_logits = jnp.take_along_axis(logits, y_flat[:, None], axis=-1)[:, 0]
            return jnp.mean(lse - tgt_logits)

        h_chunks = h_flat.reshape(n_chunks, c_size, D)
        y_chunks = y_flat.reshape(n_chunks, c_size)

        def _chunk_loss_body(carry, xs):
            hc, yc = xs
            logits = jnp.einsum("td,vd->tv", hc, embed_bf16, preferred_element_type=jnp.float32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt_logits = jnp.take_along_axis(logits, yc[:, None], axis=-1)[:, 0]
            return carry + jnp.sum(lse - tgt_logits), None

        chunk_step = jax.checkpoint(_chunk_loss_body) if use_remat else _chunk_loss_body
        total_nll, _ = jax.lax.scan(chunk_step, jnp.float32(0.0), (h_chunks, y_chunks))
        return total_nll / jnp.float32(N)

    def _forward_loss(
        params: Tuple[jax.Array, ...],
        x_ids: jax.Array,
        y_ids: jax.Array,
        active_passes: int,
        run_aux: bool,
        main_w: jax.Array,
        aux_w: jax.Array,
        training: bool,
    ) -> jax.Array:
        embed_w = params[0]
        beta_h, beta_x, bridge_w, phase_proj, gate_base, gate_phase = _unpack_torus(params, cfg.num_layers)

        # 1. Embed + Prelude -> immutable anchor x0
        h = embed_w[x_ids].astype(jnp.bfloat16)
        for i in range(cfg.pre_layers):
            h = layer_fn(h, _unpack_layer(params, i))
        x0 = h

        # 2. Core Pass 0 -> h0
        for j in range(cfg.core_layers):
            h = layer_fn(h, _unpack_layer(params, cfg.pre_layers + j))
        h0 = h

        # 3. Recurrent Core Laps p = 1 .. active_passes - 1
        bptt_start = 1 if active_passes <= 1 else max(1, active_passes - bptt_steps)
        if active_passes >= 2:
            dt = 1.0 / float(active_passes - 1)
            h_prev = h0
            for p in range(1, active_passes):
                t_phase = max(0.0, min(1.0, float(p) * dt))
                phi = jnp.asarray(_phase_basis_np(t_phase, cfg.phase_dim), dtype=jnp.float32)
                logit = gate_base + jnp.dot(gate_phase, phi)
                alpha = jnp.float32(dt) * jax.nn.sigmoid(logit)
                phase_vec = jnp.dot(phase_proj.astype(jnp.float32), phi)

                h_in = _torus_inject(h_prev, x0, beta_h, beta_x, bridge_w, phase_vec, eps)
                h_core = h_in
                for j in range(cfg.core_layers):
                    h_core = layer_fn(h_core, _unpack_layer(params, cfg.pre_layers + j))
                h_prev = _leaky_blend(h_prev, h_core, alpha)
                # Exact truncated BPTT k=bptt_steps: stop ALL gradients for laps p < bptt_start!
                if training and p < bptt_start:
                    h_prev = jax.lax.stop_gradient(h_prev)
            h_final = h_prev
        else:
            h_final = h0

        # 4. Primary Coda + CE Loss
        main_loss = _run_coda_and_ce_loss(h_final, y_ids, params)
        total_loss = main_w * main_loss

        # 5. Optional Auxiliary Pass-0 Supervision
        if run_aux and active_passes >= 2:
            aux_loss = _run_coda_and_ce_loss(h0, y_ids, params)
            total_loss = total_loss + aux_w * aux_loss

        return total_loss

    # Per-(active_passes, run_aux) statically-traced microstep gradient accumulator (in-place HBM donation!)
    def _accum_microstep(
        params: Tuple[jax.Array, ...],
        grad_acc: Tuple[jax.Array, ...],
        loss_acc: jax.Array,
        x_ids: jax.Array,
        y_ids: jax.Array,
        main_w: jax.Array,
        aux_w: jax.Array,
        active_passes: int,
        run_aux: bool,
    ) -> Tuple[Tuple[jax.Array, ...], jax.Array]:
        loss_val, grads = jax.value_and_grad(_forward_loss, argnums=0)(
            params, x_ids, y_ids, active_passes, run_aux, main_w, aux_w, True
        )
        new_grad_acc = tuple(ga + g for ga, g in zip(grad_acc, grads))
        return new_grad_acc, loss_acc + loss_val

    accum_microstep_jit = jax.jit(
        _accum_microstep,
        static_argnums=(7, 8),
        donate_argnums=(1, 2),
    )

    def _eval_loss(
        params: Tuple[jax.Array, ...],
        x_ids: jax.Array,
        y_ids: jax.Array,
        active_passes: int,
    ) -> jax.Array:
        return _forward_loss(
            params, x_ids, y_ids, active_passes, False,
            jnp.float32(1.0), jnp.float32(0.0), False,
        )

    eval_loss_jit = jax.jit(_eval_loss, static_argnums=(3,))

    # Forward logits for single-sequence text generation on TPU
    def _forward_last_logits(
        params: Tuple[jax.Array, ...],
        x_ids: jax.Array,
        active_passes: int,
    ) -> jax.Array:
        embed_w = params[0]
        final_norm = params[1]
        beta_h, beta_x, bridge_w, phase_proj, gate_base, gate_phase = _unpack_torus(params, cfg.num_layers)
        h = embed_w[x_ids].astype(jnp.bfloat16)
        for i in range(cfg.pre_layers):
            h = _layer_body(h, _unpack_layer(params, i))
        x0 = h
        for j in range(cfg.core_layers):
            h = _layer_body(h, _unpack_layer(params, cfg.pre_layers + j))
        if active_passes >= 2:
            dt = 1.0 / float(active_passes - 1)
            h_prev = h
            for p in range(1, active_passes):
                t_phase = max(0.0, min(1.0, float(p) * dt))
                phi = jnp.asarray(_phase_basis_np(t_phase, cfg.phase_dim), dtype=jnp.float32)
                logit = gate_base + jnp.dot(gate_phase, phi)
                alpha = jnp.float32(dt) * jax.nn.sigmoid(logit)
                phase_vec = jnp.dot(phase_proj.astype(jnp.float32), phi)
                h_core = _torus_inject(h_prev, x0, beta_h, beta_x, bridge_w, phase_vec, eps)
                for j in range(cfg.core_layers):
                    h_core = _layer_body(h_core, _unpack_layer(params, cfg.pre_layers + j))
                h_prev = _leaky_blend(h_prev, h_core, alpha)
            h = h_prev
        for j in range(cfg.coda_layers):
            h = _layer_body(h, _unpack_layer(params, cfg.pre_layers + cfg.core_layers + j))
        hn = _rms_norm(h, final_norm, eps)
        return jnp.einsum("bsd,vd->bsv", hn, embed_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)

    forward_logits_jit = jax.jit(_forward_last_logits, static_argnums=(2,))

    # Exact Hybrid Muon (5-step BF16 Newton-Schulz) + AdamW optimizer step (in-place HBM donation!)
    def _muon_newton_schulz_bf16(u_f32: jax.Array) -> jax.Array:
        rows, cols = u_f32.shape
        tr = rows > cols
        norm_sq = jnp.sum(u_f32 * u_f32)
        x = (u_f32 * jax.lax.rsqrt(norm_sq + jnp.float32(1e-14))).astype(jnp.bfloat16)
        if tr:
            x = x.T
        for _ in range(5):
            a = jnp.matmul(x, x.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            a2 = jnp.matmul(a, a, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            b = (jnp.float32(-4.7750) * a.astype(jnp.float32) + jnp.float32(2.0315) * a2.astype(jnp.float32)).astype(jnp.bfloat16)
            bx = jnp.matmul(b, x, preferred_element_type=jnp.float32)
            x = (jnp.float32(3.4445) * x.astype(jnp.float32) + bx).astype(jnp.bfloat16)
        if tr:
            x = x.T
        return x.astype(jnp.float32)

    def _optim_step(
        params: Tuple[jax.Array, ...],
        m_state: Tuple[jax.Array, ...],
        v_state: Tuple[jax.Array, ...],
        grad_acc: Tuple[jax.Array, ...],
        inv_accum: jax.Array,
        lr: jax.Array,
        muon_lr: jax.Array,
        bc1: jax.Array,
        bc2: jax.Array,
        grad_clip: jax.Array,
        weight_decay: jax.Array,
    ):
        # Scale accumulated gradients by 1 / grad_accum and compute global L2 norm
        grads = tuple(g * inv_accum for g in grad_acc)
        gnorm_sq = jnp.float32(0.0)
        for g in grads:
            gnorm_sq = gnorm_sq + jnp.sum(g * g)
        gnorm = jnp.sqrt(jnp.maximum(jnp.float32(0.0), gnorm_sq))
        clip_scale = jnp.where(gnorm > grad_clip, grad_clip / (gnorm + jnp.float32(1e-12)), jnp.float32(1.0))

        new_params = []
        new_m = []
        new_v = []
        mu = jnp.float32(0.95)
        b1 = jnp.float32(0.9)
        b2 = jnp.float32(0.95)
        adam_eps = jnp.float32(1e-8)

        for sp, w, m, v, g_raw in zip(specs, params, m_state, v_state, grads):
            g = g_raw * clip_scale
            if sp.use_muon:
                m_n = mu * m + g
                u = g + mu * m_n  # Nesterov momentum
                orth = _muon_newton_schulz_bf16(u)
                rows, cols = sp.shape
                rms_scale = jnp.float32(0.2 * math.sqrt(float(max(rows, cols))))
                wd_decay = (lr * weight_decay) if sp.weight_decay else jnp.float32(0.0)
                w_n = w * (jnp.float32(1.0) - wd_decay) - (muon_lr * rms_scale) * orth
                new_params.append(w_n)
                new_m.append(m_n)
                new_v.append(v)
            else:
                p_lr = (lr * jnp.float32(3.0)) if sp.is_gate else lr
                wd = weight_decay if sp.weight_decay else jnp.float32(0.0)
                m_n = b1 * m + (jnp.float32(1.0) - b1) * g
                v_n = b2 * v + (jnp.float32(1.0) - b2) * (g * g)
                m_hat = m_n / bc1
                v_hat = v_n / bc2
                w_n = w * (jnp.float32(1.0) - p_lr * wd) - p_lr * (m_hat / (jnp.sqrt(v_hat) + adam_eps))
                new_params.append(w_n)
                new_m.append(m_n)
                new_v.append(v_n)

        return tuple(new_params), tuple(new_m), tuple(new_v), gnorm

    optim_step_jit = jax.jit(_optim_step, donate_argnums=(0, 1, 2))

    return accum_microstep_jit, optim_step_jit, eval_loss_jit, forward_logits_jit


# ── Helpers: LR Schedule, Depth Sampler, Multi-Bucket Evaluation ─────────────

def compute_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    if step <= warmup_steps:
        return max_lr * (float(step) / float(max(1, warmup_steps)))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = max(0.0, min(1.0, prog))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def sample_depth(rng: np.random.Generator, force_multi_pass: bool, cur_max_p: int) -> int:
    if cur_max_p <= 1:
        return 1
    if (not force_multi_pass) and int(rng.integers(0, 100)) < 10:
        return 1
    return 2 + int(rng.integers(0, cur_max_p - 1))


def run_eval_suite(
    eval_loss_jit,
    params: Tuple[jax.Array, ...],
    specs: List[ParamSpec],
    ds: Optional[BtokDataset],
    suite_shards: List[MappedBtok],
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    step_now: int,
    tokens_seen: int,
    eval_passes: Sequence[int] = (1, 2, 4, 8),
) -> Dict[str, float]:
    results: Dict[str, float] = {}
    if ds is not None:
        ppls = []
        for p in eval_passes:
            lsum, cnt = 0.0, 0
            for bi in range(eval_batches):
                batch = ds.get_val_batch(bi, batch_size, seq_len)
                if batch is None:
                    break
                bx, by = batch
                lsum += float(eval_loss_jit(params, jnp.asarray(bx), jnp.asarray(by), p))
                cnt += 1
            mean_l = lsum / max(1, cnt)
            ppl = math.exp(min(20.0, mean_l))
            ppls.append(ppl)
            results[f"val_n{p}"] = ppl

        gb_idx = next(i for i, sp in enumerate(specs) if sp.name == "torus.nat.gate_base")
        gb = np.asarray(params[gb_idx], dtype=np.float32)
        sig_g = 1.0 / (1.0 + np.exp(-gb))
        pass_str = " | ".join(f"N={p}: {ppl:.2f}" for p, ppl in zip(eval_passes, ppls))
        print(
            f"  [EVAL step {step_now} | {tokens_seen/1e6:.2f}M tok] Val PPL: {pass_str}  "
            f"(sig(g) mean={sig_g.mean():.3f} [{sig_g.min():.3f}..{sig_g.max():.3f}])",
            flush=True,
        )

    if suite_shards:
        parts = []
        for sh in suite_shards:
            l1, l4, cnt = 0.0, 0.0, 0
            for bi in range(eval_batches):
                batch = BtokDataset.get_batch_from_shard(sh, bi, batch_size, seq_len)
                if batch is None:
                    break
                bx, by = batch
                jx, jy = jnp.asarray(bx), jnp.asarray(by)
                l1 += float(eval_loss_jit(params, jx, jy, 1))
                l4 += float(eval_loss_jit(params, jx, jy, 4))
                cnt += 1
            p1 = math.exp(min(20.0, l1 / max(1, cnt)))
            p4 = math.exp(min(20.0, l4 / max(1, cnt)))
            tag = sh.tag[4:] if sh.tag.startswith("val_") else sh.tag
            if tag.endswith(".btok"):
                tag = tag[:-5]
            results[f"suite_{tag}_n1"] = p1
            results[f"suite_{tag}_n4"] = p4
            parts.append(f"{tag}: {p1:.2f}->{p4:.2f}")
        print(f"  [SUITE step {step_now} (N=1 -> N=4)] | " + " | ".join(parts), flush=True)
    return results


# ── Main CLI Entrypoint ──────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Braid Toroid v2 Pure-JAX TPU v6e-1/v5e-1 Trainer & Evaluator")
    ap.add_argument("--run-name", default="toroid-500m-spiral")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--run-dir", default="./runs")
    ap.add_argument("--eval-suite", default="")
    ap.add_argument("--curriculum-file", default="")
    ap.add_argument("--depth-curriculum", action="store_true")
    ap.add_argument("--curriculum-steps", type=int, default=0)

    # Architecture (defaults: exact 520.21M Toroid v2!)
    ap.add_argument("--vocab-size", type=int, default=49152)
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--ffn", type=int, default=5120)
    ap.add_argument("--pre-layers", type=int, default=2)
    ap.add_argument("--core-layers", type=int, default=6)
    ap.add_argument("--coda-layers", type=int, default=2)
    ap.add_argument("--phase-dim", type=int, default=16)
    ap.add_argument("--rope-theta", type=float, default=500000.0)
    ap.add_argument("--norm-eps", type=float, default=1e-5)

    # Training hyperparameters
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--chunk-tokens", type=int, default=2048)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--bptt-steps", type=int, default=3)
    ap.add_argument("--aux-pass0", type=float, default=0.15)
    ap.add_argument("--aux-every", type=int, default=4)
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--min-lr", type=float, default=4.5e-5)
    ap.add_argument("--muon-lr-mult", type=float, default=2.5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--no-muon", action="store_true")
    ap.add_argument("--no-remat", action="store_true")
    ap.add_argument("--no-dpa", action="store_true", help="Disable jax.nn.dot_product_attention (use manual causal GQA)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--load-safetensors", default="", help="Load weights from an existing Braid checkpoint dir")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate checkpoint on eval-suite & exit")
    ap.add_argument("--bench-passes", default="1,2,4,8")
    ap.add_argument("--generate-prompt", default="", help="Optional prompt to sample after eval")
    ap.add_argument("--gen-tokens", type=int, default=96)
    ap.add_argument("--gen-passes", type=int, default=4)
    args = ap.parse_args()

    # Auto-load config.json when --load-safetensors is given
    if args.load_safetensors and os.path.exists(os.path.join(args.load_safetensors, "config.json")):
        with open(os.path.join(args.load_safetensors, "config.json"), "r", encoding="utf-8") as f:
            cj = json.load(f)
        pre_l = int(cj.get("torus_start", args.pre_layers))
        end_l = int(cj.get("torus_end", pre_l + args.core_layers))
        num_l = int(cj.get("num_layers", pre_l + args.core_layers + args.coda_layers))
        cfg = ModelCfg(
            vocab_size=int(cj.get("vocab_size", args.vocab_size)),
            hidden_size=int(cj.get("hidden_size", args.dim)),
            num_heads=int(cj.get("num_attention_heads", args.heads)),
            num_kv_heads=int(cj.get("num_kv_heads", args.kv_heads)),
            head_dim=int(cj.get("head_dim", args.head_dim)),
            intermediate_size=int(cj.get("intermediate_size", args.ffn)),
            pre_layers=pre_l,
            core_layers=end_l - pre_l,
            coda_layers=num_l - end_l,
            phase_dim=int(cj.get("torus_phase_dim", args.phase_dim)),
            rope_theta=float(cj.get("rope_theta", args.rope_theta)),
            norm_eps=float(cj.get("norm_eps", args.norm_eps)),
        )
    else:
        cfg = ModelCfg(
            vocab_size=args.vocab_size,
            hidden_size=args.dim,
            num_heads=args.heads,
            num_kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            intermediate_size=args.ffn,
            pre_layers=args.pre_layers,
            core_layers=args.core_layers,
            coda_layers=args.coda_layers,
            phase_dim=args.phase_dim,
            rope_theta=args.rope_theta,
            norm_eps=args.norm_eps,
        )

    specs = build_param_specs(cfg, enable_muon=(not args.no_muon))
    n_params = sum(sp.numel for sp in specs)
    devs = jax.devices()
    dev = devs[0]

    # Auto-size microbatch & grad_accum to hold exact 65,536 tok/step (at S=1024) for TPU v6e (32GB) vs v5e (16GB)
    if args.batch_size <= 0:
        dk = str(getattr(dev, "device_kind", dev)).lower()
        if ("v6" in dk) or ("v4" in dk) or ("v5p" in dk):
            args.batch_size, args.grad_accum = 8, 8
        else:
            args.batch_size, args.grad_accum = 4, 16

    # Probe whether jax.nn.dot_product_attention supports GQA on this JAX/backend
    use_dpa = (not args.no_dpa) and hasattr(jax.nn, "dot_product_attention")
    if use_dpa:
        try:
            _q = jnp.zeros((1, 8, cfg.num_heads, cfg.head_dim), dtype=jnp.bfloat16)
            _k = jnp.zeros((1, 8, cfg.num_kv_heads, cfg.head_dim), dtype=jnp.bfloat16)
            _ = jax.nn.dot_product_attention(_q, _k, _k, is_causal=True)
        except Exception as exc:
            print(f"[warn] jax.nn.dot_product_attention GQA probe fell back to manual causal GQA: {exc}", flush=True)
            use_dpa = False

    accum_microstep_jit, optim_step_jit, eval_loss_jit, forward_logits_jit = build_toroid_fns(
        cfg, specs, args.seq_len, args.bptt_steps,
        chunk_tokens=args.chunk_tokens,
        use_remat=(not args.no_remat),
        use_dot_product_attn=use_dpa,
    )

    # Load evaluation suite shards if provided
    suite_shards: List[MappedBtok] = []
    if args.eval_suite and os.path.isdir(args.eval_suite):
        for p in sorted(glob.glob(os.path.join(args.eval_suite, "val_*.btok"))):
            suite_shards.append(MappedBtok(p, os.path.basename(p)))

    # ── Eval-Only & Text Generation Mode ─────────────────────────────────────
    if args.eval_only or args.generate_prompt:
        ckpt_dir = args.load_safetensors or os.path.join(args.run_dir, args.run_name)
        st_path = os.path.join(ckpt_dir, "model.safetensors")
        loaded = read_safetensors(st_path)
        params = tuple(jax.device_put(loaded[sp.name].astype(np.float32), dev) for sp in specs)
        print(f"Loaded {n_params/1e6:.2f}M params from {st_path} onto {dev}", flush=True)

        if args.eval_only:
            bench_passes = [int(x) for x in args.bench_passes.split(",") if x.strip()]
            for sh in suite_shards:
                tag = sh.tag[4:-5] if sh.tag.startswith("val_") and sh.tag.endswith(".btok") else sh.tag
                row = []
                for p in bench_passes:
                    lsum, cnt = 0.0, 0
                    for bi in range(args.eval_batches):
                        batch = BtokDataset.get_batch_from_shard(sh, bi, args.batch_size, args.seq_len)
                        if batch is None:
                            break
                        bx, by = batch
                        lsum += float(eval_loss_jit(params, jnp.asarray(bx), jnp.asarray(by), p))
                        cnt += 1
                    mean_l = lsum / max(1, cnt)
                    row.append(f"N={p}: loss={mean_l:.4f} ppl={math.exp(min(20.0, mean_l)):.2f}")
                print(f"  [{tag:10s}] " + " | ".join(row), flush=True)

        if args.generate_prompt:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
            ids = tok.encode(args.generate_prompt, add_special_tokens=False)
            gen_rng = np.random.default_rng(args.seed)
            for _ in range(args.gen_tokens):
                ctx = ids[-args.seq_len:]
                cur_len = len(ctx)
                pad_ids = np.zeros((1, args.seq_len), dtype=np.int32)
                pad_ids[0, :cur_len] = ctx
                logits = np.asarray(forward_logits_jit(params, jnp.asarray(pad_ids), args.gen_passes)[0, cur_len - 1], dtype=np.float32)
                # Mild temperature + top-p sampling (T=0.7, top_p=0.9)
                logits = logits / 0.7
                logits -= logits.max()
                probs = np.exp(logits)
                probs /= probs.sum()
                order = np.argsort(probs)[::-1]
                csum = np.cumsum(probs[order])
                cut = int(np.searchsorted(csum, 0.9)) + 1
                top_idx = order[:max(1, cut)]
                top_p = probs[top_idx]
                top_p /= top_p.sum()
                nxt = int(gen_rng.choice(top_idx, p=top_p))
                if nxt == 0:
                    break
                ids.append(nxt)
            print(f"\n=== SAMPLE (N={args.gen_passes}) ===\n{tok.decode(ids)}\n", flush=True)
        return

    # ── Full Pretraining Mode ────────────────────────────────────────────────
    if not args.data_dir:
        raise RuntimeError("--data-dir is required for pretraining")
    ds = BtokDataset(args.data_dir, args.curriculum_file)
    out_dir = os.path.join(args.run_dir, args.run_name)
    os.makedirs(out_dir, exist_ok=True)

    start_step = 0
    tokens_seen = 0
    rng_seed = args.seed
    resumed = False

    if args.resume:
        loaded_opt = load_braid_optimizer_resume(out_dir, specs)
        if loaded_opt is not None:
            params_np, m_np, v_np, start_step, tokens_seen, rng_seed = loaded_opt
            resumed = True
            print(f"[pretrain-jax] Resumed '{args.run_name}' from step {start_step} ({tokens_seen/1e6:.2f}M tok)", flush=True)

    if not resumed:
        if args.load_safetensors:
            st = read_safetensors(os.path.join(args.load_safetensors, "model.safetensors"))
            params_np = [st[sp.name].astype(np.float32) for sp in specs]
        else:
            params_np = init_params_np(cfg, specs, args.seed)
        m_np = [np.zeros(sp.shape, dtype=np.float32) for sp in specs]
        v_np = [np.zeros((0,), dtype=np.float32) if sp.use_muon else np.zeros(sp.shape, dtype=np.float32) for sp in specs]

    params = tuple(jax.device_put(a, dev) for a in params_np)
    m_state = tuple(jax.device_put(a, dev) for a in m_np)
    v_state = tuple(jax.device_put(a, dev) for a in v_np)
    del params_np, m_np, v_np

    tok_per_step = args.batch_size * args.seq_len * args.grad_accum
    aux_every = max(1, min(args.aux_every, max(1, args.grad_accum)))
    curriculum_denom = args.curriculum_steps if args.curriculum_steps > 0 else max(1, args.steps)
    end_step = min(args.steps, args.stop_step) if args.stop_step > 0 else args.steps
    rng = np.random.default_rng(rng_seed)

    # Graceful SIGINT/SIGTERM checkpoint handler (Colab session timeout / user interrupt)
    stop_requested = [False]
    def _handle_sig(signum, frame):
        stop_requested[0] = True
    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    print(
        f"\n=== BRAID NATIVE TOROID v2 — JAX TPU PRETRAINING ===\n"
        f"  Device     : {dev} (backend={jax.default_backend()}, count={len(devs)})\n"
        f"  Run        : {args.run_name} -> {out_dir}\n"
        f"  Model      : {n_params/1e6:.2f}M unique params (D={cfg.hidden_size}, Hq={cfg.num_heads}, Hkv={cfg.num_kv_heads}, "
        f"Dh={cfg.head_dim}, FFN={cfg.intermediate_size}, {cfg.pre_layers}+{cfg.core_layers}xN+{cfg.coda_layers}L, V={cfg.vocab_size})\n"
        f"  Recurrence : N in [1..{args.passes}] ({'DEPTH CURRICULUM' if args.depth_curriculum else 'fixed'}), "
        f"BPTT k={args.bptt_steps}, auxPass0={args.aux_pass0:.2f} (1/{aux_every} microsteps)\n"
        f"  Curriculum : {ds.sched.name if ds.sched else 'FLAT UNIFORM'} [span={curriculum_denom} steps]\n"
        f"  Optimizer  : {'AdamW' if args.no_muon else 'Muon (5-step BF16 NS, mult=' + str(args.muon_lr_mult) + ') + AdamW (gates 3x)'}\n"
        f"  Batch      : B={args.batch_size} x S={args.seq_len} x accum={args.grad_accum} = {tok_per_step:,} tok/step\n"
        f"  Compute    : remat={'ON' if not args.no_remat else 'OFF'} | DPA={'ON' if use_dpa else 'manual'} | chunkToks={args.chunk_tokens}\n"
        f"  Dataset    : {ds.train_tokens/1e6:.2f}M train ({len(ds.train)} shards) | {ds.val_tokens/1e6:.2f}M val | suite={len(suite_shards)} buckets\n"
        f"=====================================================",
        flush=True,
    )
    if ds.sched is not None:
        tr_str = " ".join(f"{tr}={r/1e6:.1f}(c:{c/1e6:.2f})" for tr, r, c in zip(ds.sched.tracks, ds.sched_raw, ds.sched_canon))
        print(f"  Tracks (M) : {tr_str} | canonUpsample={ds.sched.canon_upsample:.1f}x", flush=True)

    ema_loss = 0.0
    last_done_step = start_step
    saved_last = False
    t_run0 = time.time()
    t_win0 = t_run0
    win_tokens = 0
    inv_accum_j = jnp.float32(1.0 / float(args.grad_accum))
    grad_clip_j = jnp.float32(args.grad_clip)
    wd_j = jnp.float32(args.wd)

    for step in range(start_step + 1, end_step + 1):
        if stop_requested[0]:
            print(f"\n[pretrain-jax] Graceful stop requested — saving checkpoint at step {last_done_step}...", flush=True)
            break

        cur_prog = max(0.0, min(1.0, float(step) / float(curriculum_denom)))
        track_w = None
        sched_max_p = 0
        if ds.sched is not None:
            track_w, sched_max_p = ds.sched.eval_at(cur_prog)

        cur_max_p = args.passes
        if args.depth_curriculum and args.passes >= 2:
            if ds.sched is not None and sched_max_p > 0:
                cur_max_p = max(1, min(args.passes, sched_max_p))
            elif cur_prog < 0.25:
                cur_max_p = min(2, args.passes)
            elif cur_prog < 0.60:
                cur_max_p = min(4, args.passes)

        # Allocate fresh zero grad accumulator for this step (donated in-place through all microsteps + optim!)
        grad_acc = tuple(jnp.zeros(sp.shape, dtype=jnp.float32) for sp in specs)
        loss_acc = jnp.float32(0.0)
        pass_sum = 0

        for acc in range(args.grad_accum):
            bx, by = ds.sample_train_batch(args.batch_size, args.seq_len, rng, track_w=track_w)
            run_aux = (cur_max_p >= 2) and (args.aux_pass0 > 0.0) and (acc % aux_every == 0)
            active_p = sample_depth(rng, run_aux, cur_max_p)
            pass_sum += active_p
            main_w = (1.0 - args.aux_pass0) if (active_p >= 2 and args.aux_pass0 > 0.0) else 1.0
            aux_w = (args.aux_pass0 * float(aux_every)) if run_aux else 0.0

            grad_acc, loss_acc = accum_microstep_jit(
                params, grad_acc, loss_acc,
                jnp.asarray(bx), jnp.asarray(by),
                jnp.float32(main_w), jnp.float32(aux_w),
                active_p, run_aux,
            )

        lr = compute_lr(step, args.warmup, args.steps, args.lr, args.min_lr)
        muon_lr = lr * args.muon_lr_mult
        bc1 = 1.0 - (0.9 ** float(step))
        bc2 = 1.0 - (0.95 ** float(step))

        params, m_state, v_state, gnorm_j = optim_step_jit(
            params, m_state, v_state, grad_acc,
            inv_accum_j, jnp.float32(lr), jnp.float32(muon_lr),
            jnp.float32(bc1), jnp.float32(bc2), grad_clip_j, wd_j,
        )

        tokens_seen += tok_per_step
        win_tokens += tok_per_step
        last_done_step = step
        saved_last = False

        if step == start_step + 1 or step % args.log_every == 0 or step == end_step:
            step_loss = float(loss_acc) / float(args.grad_accum)
            gnorm = float(gnorm_j)
            ema_loss = step_loss if ema_loss == 0.0 else (0.95 * ema_loss + 0.05 * step_loss)
            now = time.time()
            win_dt = max(1e-3, now - t_win0)
            tps = float(win_tokens) / win_dt
            t_win0 = now
            win_tokens = 0
            avg_p = float(pass_sum) / float(args.grad_accum)
            eta_h = ((end_step - step) * tok_per_step) / max(1.0, tps) / 3600.0
            print(
                f"step {step:6d}/{args.steps} | loss {step_loss:.4f} (ema {ema_loss:.4f}) | "
                f"gnorm {gnorm:.2f} | lr {lr:.2e} | N={avg_p:.1f}/{cur_max_p} | "
                f"{tps:,.0f} tok/s | {tokens_seen/1e6:.2f}M tok | ETA {eta_h:.1f}h",
                flush=True,
            )

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == end_step):
            run_eval_suite(
                eval_loss_jit, params, specs, ds, suite_shards,
                args.batch_size, args.seq_len, args.eval_batches, step, tokens_seen,
            )

        if args.save_every > 0 and (step % args.save_every == 0 or step == end_step):
            next_seed = int(rng.integers(0, (1 << 63) - 1))
            save_braid_checkpoint(
                out_dir, args.run_name, cfg, specs, params, m_state, v_state,
                step, tokens_seen, next_seed, save_optim=True,
            )
            saved_last = True

    if not saved_last and last_done_step > start_step:
        next_seed = int(rng.integers(0, (1 << 63) - 1))
        save_braid_checkpoint(
            out_dir, args.run_name, cfg, specs, params, m_state, v_state,
            last_done_step, tokens_seen, next_seed, save_optim=True,
        )

    tot_min = (time.time() - t_run0) / 60.0
    print(f"\n=== DONE '{args.run_name}' at step {last_done_step} ({tokens_seen/1e6:.2f}M tok) in {tot_min:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
