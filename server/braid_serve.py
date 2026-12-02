#!/usr/bin/env python3
"""Braid Serve — GPU inference & mechanistic interpretability server for Kotodama Strands models.

Runs ``hf:LuxiaSL/kotodama-strands-500m`` (revisions: main, shared, private, trunk, ctrl) or any
Kotodama checkpoint on CUDA, exposing:
  * Live Strands controls: Voice Dial (StrandMerge.mix), present mask, strand_cut, strand_delta_off,
    interactive KxK strand_hear matrix, and link value_off zeroing.
  * Per-token fronting attribution (merge_w) and per-layer Link Attention Mass (by_source + null slot).
  * Multi-self Memory Planting Lab (shared trunk tick -1 + per-self private texts & ticks).
  * 4-way causal lesion comparison (plain / links live / links cut / deltas off).
  * Live Entropy-Gradient Steering Vectors (EGVs: V7, Vrepperp, Vmargin, Veos) with block-persistent
    write rules (K / N / S), span control (decode / uniform), and MLP neuron clamping.
  * Geometric health telemetry (RankMe, anisotropy, AttnRes Energy Routing TV) + Kotodama sampling laws.
  * OpenAI-compatible /v1/completions and /v1/chat/completions endpoints.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import threading
import time
import types
import uuid
from dataclasses import fields
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from kotodama import ckpt, presets
from kotodama.model import strands as st
from kotodama.model.decode_engine import compute_steer_points
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.serve.laws import LAWS

PAD_TICK = 2**30
DEFAULT_REPO = "LuxiaSL/kotodama-strands-500m"
REVISIONS = ("main", "shared", "private", "trunk", "ctrl")
EGV_DIR = Path(__file__).resolve().parents[1] / "egv_banks"
EGV_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINTS_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

import sys as _sys
_SERVER_DIR = str(Path(__file__).resolve().parent)
if _SERVER_DIR not in _sys.path:
    _sys.path.insert(0, _SERVER_DIR)
import braid_grow as _bg  # noqa: E402


def list_local_checkpoints() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not CHECKPOINTS_DIR.exists():
        return items
    for d in sorted(CHECKPOINTS_DIR.iterdir()):
        if not d.is_dir() or not (d / "model.safetensors").exists():
            continue
        meta_p = d / "braid_meta.json"
        meta = {}
        if meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        cfg_p = d / "config.json"
        k_val = int(meta.get("strand_k", 0))
        if not k_val and cfg_p.exists():
            try:
                k_val = int(json.loads(cfg_p.read_text(encoding="utf-8")).get("strand_k", 0))
            except Exception:
                pass
        items.append({
            "name": d.name,
            "ref": str(d),
            "strand_k": k_val,
            "mode": meta.get("mode", "domain"),
            "memory_policy": meta.get("memory_policy", "shared"),
            "self_names": meta.get("self_names", [f"S{i}" for i in range(k_val)]),
            "base": meta.get("base", ""),
            "created_at": meta.get("created_at", ""),
        })
    return items

# Fast SDPA link path: avoids per-token-length flex_attention recompiles during interactive decode
# while preserving bit-equivalent attention math and live link.last_mass telemetry.
_ORIG_JOINT_BLOCK_MASK = st.joint_block_mask
_ORIG_FLEX_BLOCK_MASK = st.flex_block_mask
_USE_SDPA_LINKS = True


def _fast_joint_block_mask(*args: Any, **kwargs: Any) -> Any:
    if _USE_SDPA_LINKS:
        return None
    return _ORIG_JOINT_BLOCK_MASK(*args, **kwargs)


def _fast_flex_block_mask(*args: Any, **kwargs: Any) -> Any:
    if _USE_SDPA_LINKS:
        return None
    return _ORIG_FLEX_BLOCK_MASK(*args, **kwargs)


st.joint_block_mask = _fast_joint_block_mask
st.flex_block_mask = _fast_flex_block_mask

_ORIG_LINK_FORWARD = st.StrandLink.forward


def _fast_link_forward(self: st.StrandLink, *args: Any, **kwargs: Any) -> torch.Tensor:
    if _USE_SDPA_LINKS and kwargs.get("impl", "auto") == "auto":
        kwargs["impl"] = "sdpa"
    return _ORIG_LINK_FORWARD(self, *args, **kwargs)


st.StrandLink.forward = _fast_link_forward


def _apply_sampling(logits: torch.Tensor, *, temperature: float = 0.75, top_k: int = 0,
                    top_p: float = 0.0, min_p: float = 0.0, repetition_penalty: float = 1.2,
                    seen_ids: Optional[list[int]] = None,
                    generator: Optional[torch.Generator] = None) -> tuple[int, float, float]:
    """Sample one token using Kotodama sampling laws; returns (token_id, entropy_nats, top_prob)."""
    lg = logits.float().clone()
    if repetition_penalty != 1.0 and seen_ids:
        uniq = torch.tensor(list(set(seen_ids)), device=lg.device, dtype=torch.long)
        vals = lg[uniq]
        lg[uniq] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

    probs_raw = torch.softmax(lg, dim=-1)
    entropy = float(-(probs_raw * torch.log(probs_raw.clamp_min(1e-30))).sum().item())
    top_prob = float(probs_raw.max().item())

    if temperature <= 1e-4:
        return int(lg.argmax().item()), entropy, top_prob

    lg = lg / temperature
    probs = torch.softmax(lg, dim=-1)

    if min_p > 0.0:
        thresh = probs.max() * min_p
        probs = torch.where(probs >= thresh, probs, torch.zeros_like(probs))

    if top_k > 0 and top_k < probs.numel():
        v, idx = probs.topk(top_k)
        masked = torch.zeros_like(probs)
        masked.scatter_(0, idx, v)
        probs = masked

    if 0.0 < top_p < 1.0:
        sp, si = probs.sort(descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p
        keep[0] = True
        sp = sp * keep
        s = sp.sum()
        if s > 0:
            pick = int(si[torch.multinomial(sp / s, 1, generator=generator)].item())
            return pick, entropy, top_prob

    total = probs.sum()
    if total <= 0 or not torch.isfinite(total):
        return int(lg.argmax().item()), entropy, top_prob
    pick = int(torch.multinomial(probs / total, 1, generator=generator).item())
    return pick, entropy, top_prob


def _geometric_metrics(hidden: torch.Tensor) -> dict[str, float]:
    """Compute Kotodama geometric health metrics (RankMe, anisotropy, rms_norm) on a (S, D) tensor."""
    h = hidden.detach().float()
    if h.ndim == 3:
        h = h.reshape(-1, h.shape[-1])
    if h.shape[0] < 2:
        rms = float(h.pow(2).mean().sqrt().item()) if h.numel() else 0.0
        return {"rankme": 1.0, "anisotropy": 1.0, "rms_norm": round(rms, 4)}
    rms = float(h.pow(2).mean().sqrt().item())
    # RankMe: exp(entropy of singular values)
    hc = h - h.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(hc)
    p = s / s.sum().clamp_min(1e-12)
    rankme = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
    # Anisotropy: mean pairwise cosine similarity
    hn = F.normalize(h, dim=-1)
    n = min(h.shape[0], 128)
    sub = hn[-n:]
    gram = sub @ sub.T
    mask = ~torch.eye(n, device=gram.device, dtype=torch.bool)
    aniso = float(gram[mask].mean().item()) if n > 1 else 1.0
    return {
        "rankme": round(rankme, 2),
        "anisotropy": round(aniso, 4),
        "rms_norm": round(rms, 4),
    }


def _make_strand_batch(rows: list[tuple[list[int], list[int]]], dev: torch.device
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    L = max(1, max((len(i) for i, _ in rows), default=1))
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    ticks = torch.full((len(rows), L), PAD_TICK, dtype=torch.long)
    valid = torch.zeros(len(rows), L, dtype=torch.bool)
    for r, (i_, t_) in enumerate(rows):
        if i_:
            ids[r, :len(i_)] = torch.tensor(i_, dtype=torch.long)
            ticks[r, :len(t_)] = torch.tensor(t_, dtype=torch.long)
            valid[r, :len(i_)] = True
    return ids.to(dev), ticks.to(dev), valid.to(dev)


class BraidEngine:
    """Thread-safe holder for the active Kotodama Strands model, lesion switches, EGV bank, and telemetry."""

    def __init__(self, device_str: str = "cuda:0") -> None:
        self.lock = threading.Lock()
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(presets.TOKENIZER_NAME)
        self.model: Optional[KotodamaModel] = None
        self.lm_head_f32: Optional[torch.Tensor] = None
        self.model_ref: str = ""
        self.revision: str = ""
        self.self_names: list[str] = []
        self.load_ms: float = 0.0

        # Live Strands state
        self.mix: Optional[list[float]] = None
        self.present: Optional[list[int]] = None
        self.strand_cut: bool = False
        self.strand_delta_off: bool = False
        self.strand_hear: Optional[list[list[int]]] = None
        self.value_off: list[int] = []

        # Live EGV Steering & Lever state
        self.egv_bank_path: str = ""
        self.egv_site: int = 18
        self.egv_vectors: dict[str, torch.Tensor] = {}   # name -> unit vector (D,) fp32 on device
        self.egv_norms: dict[int, float] = {}            # layer -> median residual norm
        self.egv_meta: dict[str, Any] = {}
        self.lever_doses: dict[str, float] = {}          # e.g. {"V7": 0.0, "Vrepperp": 0.0, ...}
        self.lever_rule: str = "K"                       # K | N | S
        self.lever_span: str = "decode"                  # decode | uniform
        self.act_clamp: Optional[dict[str, Any]] = None  # {"layer", "neurons", "alpha", "mu"}

        # Last captured telemetry
        self.last_link_mass: dict[str, Any] = {}
        self.last_telemetry: dict[str, Any] = {
            "rankme": 0.0,
            "anisotropy": 0.0,
            "rms_norm": 0.0,
            "energy_tv_mean": 0.0,
            "energy_tv_max": 0.0,
            "energy_tv_by_layer": [],
        }

    @property
    def strand_k(self) -> int:
        if self.model is None:
            return 0
        return int(self.model.config.strand_k or 0)

    def load_model(self, ref: str) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            if self.model is not None:
                del self.model
                self.model = None
                self.lm_head_f32 = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            ck = ckpt.load(ref)
            valid_names = {f.name for f in fields(KotodamaModelConfig)}
            cfg_d = {k: v for k, v in ck["config"].items() if k in valid_names}
            # Normalize B200-only kernels cleanly to RTX 4090 / 2070S compatible SDPA + Liger
            if cfg_d.get("attn_impl") in ("fa4", "fa2"):
                cfg_d["attn_impl"] = "sdpa"
            cfg_d["liger_rmsnorm_tuned"] = False
            cfg = KotodamaModelConfig(**cfg_d)
            model = KotodamaModel(cfg, init_weights=False)
            model.load_state_dict(ck["model"])
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            model = model.to(self.device, dtype).eval()

            self.model = model
            self.lm_head_f32 = model.get_lm_head_weight().detach().float()
            self.model_ref = ref
            ref_path = Path(ref)
            if ref_path.is_dir() and (ref_path / "model.safetensors").exists():
                self.revision = f"local:{ref_path.name}"
                meta_p = ref_path / "braid_meta.json"
                if meta_p.exists():
                    try:
                        self.self_names = list(json.loads(meta_p.read_text(encoding="utf-8")).get("self_names", []))
                    except Exception:
                        self.self_names = []
                else:
                    self.self_names = []
            else:
                self.revision = ref.split("@", 1)[1] if "@" in ref else "main"
                self.self_names = (["S0", "S1", "S2", "S3", "S4 (Tweets)"]
                                   if (self.revision == "main" and cfg.strand_k == 5)
                                   else [f"S{i}" for i in range(int(cfg.strand_k or 0))])
            if len(self.self_names) != int(cfg.strand_k or 0):
                self.self_names = [f"S{i}" for i in range(int(cfg.strand_k or 0))]
            self.load_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            # Reset strands state to clean neutral defaults for this K
            self.mix = None
            self.present = None
            self.strand_cut = False
            self.strand_delta_off = False
            self.strand_hear = None
            self.value_off = []
            self._sync_strands_to_model()

            # Load cached EGV bank if one already exists for this revision
            self._try_load_cached_egv()
            self.last_link_mass = {}
            return self._state_unlocked()

    def _sync_strands_to_model(self) -> None:
        m = self.model
        if m is None or not m.config.strand_k:
            return
        K = m.config.strand_k
        m.strand_cut = bool(self.strand_cut)
        m.strand_delta_off = bool(self.strand_delta_off)
        if self.strand_hear is not None and len(self.strand_hear) == K:
            m.strand_hear = torch.tensor(self.strand_hear, dtype=torch.float32, device=self.device)
        else:
            m.strand_hear = None
        if hasattr(m, "strand_merge"):
            m.strand_merge.present = list(self.present) if self.present else None
            m.strand_merge.mix = list(self.mix) if self.mix else None
        if hasattr(m, "strand_links"):
            voff = [int(i) for i in self.value_off if 0 <= int(i) < K]
            for lk in m.strand_links.values():
                lk.value_off = voff if voff else None

    def set_strands_state(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.model is None:
                raise HTTPException(status_code=503, detail="No model loaded")
            K = self.strand_k
            if payload.get("reset"):
                self.mix = None
                self.present = None
                self.strand_cut = False
                self.strand_delta_off = False
                self.strand_hear = None
                self.value_off = []
            if "strand_cut" in payload:
                self.strand_cut = bool(payload["strand_cut"])
            if "strand_delta_off" in payload:
                self.strand_delta_off = bool(payload["strand_delta_off"])
            if "present" in payload:
                p = payload["present"]
                if p is None or len(p) == 0 or len(p) == K:
                    self.present = None
                else:
                    self.present = sorted({int(x) for x in p if 0 <= int(x) < K})
            if "mix" in payload:
                mx = payload["mix"]
                if mx is None:
                    self.mix = None
                else:
                    if len(mx) != K:
                        raise HTTPException(status_code=400, detail=f"mix must have {K} entries")
                    vals = [max(0.0, float(x)) for x in mx]
                    if self.present is not None:
                        for idx in range(K):
                            if idx not in self.present:
                                vals[idx] = 0.0
                    if sum(vals) <= 0.0:
                        raise HTTPException(status_code=400, detail="mix must have positive sum")
                    self.mix = vals
            if "strand_hear" in payload:
                hr = payload["strand_hear"]
                if hr is None:
                    self.strand_hear = None
                else:
                    if len(hr) != K or any(len(row) != K for row in hr):
                        raise HTTPException(status_code=400, detail=f"strand_hear must be {K}x{K}")
                    self.strand_hear = [[1 if int(v) else 0 for v in row] for row in hr]
                    if all(v == 1 for row in self.strand_hear for v in row):
                        self.strand_hear = None
            if "value_off" in payload:
                self.value_off = sorted({int(x) for x in (payload["value_off"] or []) if 0 <= int(x) < K})
            self._sync_strands_to_model()
            return self._state_unlocked()

    def _collect_link_mass(self) -> dict[str, Any]:
        m = self.model
        if m is None or not hasattr(m, "strand_links"):
            return {}
        out: dict[str, Any] = {}
        K = self.strand_k
        for lyr_s in sorted(m.strand_links.keys(), key=lambda x: int(x)):
            lk = m.strand_links[lyr_s]
            lm = getattr(lk, "last_mass", None)
            if not lm:
                continue
            # by_source: (n, H, T, K), null: (n, H, T) -> average over heads & positions for last episode
            bs = lm["by_source"][:K].float().mean(dim=(1, 2)).cpu().tolist()
            nl = lm["null"][:K].float().mean(dim=(1, 2)).cpu().tolist()
            out[lyr_s] = {
                "by_source": [[round(float(v), 4) for v in row] for row in bs],
                "null": [round(float(v), 4) for v in nl],
                "write_size": round(float(lk.write_size().item()), 4),
            }
        return out

    def _active_steering_plan(self) -> dict[int, torch.Tensor]:
        """Resolve active EGV doses + rule (K/N/S) into per-layer residual write vectors (D,) fp32."""
        m = self.model
        if m is None or not self.egv_vectors or not self.lever_doses:
            return {}
        base_vec: Optional[torch.Tensor] = None
        site_norm = float(self.egv_norms.get(self.egv_site, 1.0))
        for name, dose in self.lever_doses.items():
            if abs(float(dose)) < 1e-6:
                continue
            vec = self.egv_vectors.get(name)
            if vec is None:
                continue
            contrib = vec * float(dose) * site_norm
            base_vec = contrib if base_vec is None else (base_vec + contrib)
        if base_vec is None:
            return {}
        boundaries = [s for s, _ in getattr(m, "_attn_res_block_ranges", [(0, m.config.num_layers)])]
        if self.lever_rule == "S":
            points = (self.egv_site,)
        else:
            points = compute_steer_points(self.egv_site, boundaries, m.config.num_layers)
        plan: dict[int, torch.Tensor] = {}
        for lyr in points:
            if self.lever_rule == "N" and lyr in self.egv_norms and site_norm > 0:
                scale = float(self.egv_norms[lyr]) / site_norm
                plan[lyr] = base_vec * scale
            else:
                plan[lyr] = base_vec
        return plan

    @contextlib.contextmanager
    def _apply_levers(self, *, prompt_len: int = 0):
        """Temporarily wrap attn_sublayer / mlp_sublayer to inject block-persistent levers + neuron clamping."""
        m = self.model
        plan = self._active_steering_plan()
        clamp = self.act_clamp
        if m is None or (not plan and not clamp):
            yield
            return
        saved: list[tuple[Any, str, Any]] = []
        try:
            for lyr, row_f32 in plan.items():
                blk = m.layers[lyr]
                orig = blk.attn_sublayer
                saved.append((blk, "attn_sublayer", blk.__dict__.get("attn_sublayer")))
                span = self.lever_span

                def _make_attn_hook(fn, delta_vec: torch.Tensor, sp: str, p_len: int):
                    def wrapped(self_blk, *args, **kwargs):
                        out = fn(*args, **kwargs)
                        d = delta_vec.to(out.device, out.dtype)
                        if sp == "decode" and p_len > 0 and out.shape[1] > p_len:
                            out = out.clone()
                            out[:, p_len:, :] = out[:, p_len:, :] + d
                            return out
                        elif sp == "decode" and p_len > 0 and out.shape[1] <= p_len:
                            # Apply only to the final prompt position predicting the first generated token
                            out = out.clone()
                            out[:, -1:, :] = out[:, -1:, :] + d
                            return out
                        return out + d
                    return wrapped

                blk.attn_sublayer = types.MethodType(_make_attn_hook(orig, row_f32, span, prompt_len), blk)

            if clamp and abs(float(clamp.get("alpha", 0.0))) > 1e-6 and clamp.get("neurons"):
                c_lyr = int(clamp["layer"])
                if 0 <= c_lyr < m.config.num_layers:
                    ffn = m.layers[c_lyr].ffn
                    orig_down = ffn.down_proj.forward
                    saved.append((ffn.down_proj, "forward", ffn.down_proj.__dict__.get("forward")))
                    n_idx = torch.tensor([int(i) for i in clamp["neurons"]], device=self.device, dtype=torch.long)
                    alpha = float(clamp["alpha"])
                    mu = float(clamp.get("mu", 0.0))

                    def _make_act_hook(fn, idx_t, a_val, mu_val):
                        def wrapped_down(x):
                            x2 = x.clone()
                            x2[..., idx_t] = x2[..., idx_t] * (1.0 - a_val) + a_val * mu_val
                            return fn(x2)
                        return wrapped_down

                    ffn.down_proj.forward = _make_act_hook(orig_down, n_idx, alpha, mu)
            yield
        finally:
            for obj, attr, prev in saved:
                if prev is None:
                    obj.__dict__.pop(attr, None)
                else:
                    setattr(obj, attr, prev)

    def _run_forward(self, ids: torch.Tensor, *, strand_ticks: Optional[torch.Tensor] = None,
                     strand_valid: Optional[torch.Tensor] = None,
                     strand_merge_mid: bool = False,
                     record_mass: bool = False,
                     record_energy_tv: bool = False,
                     prompt_len: int = 0) -> dict[str, Any]:
        m = self.model
        assert m is not None
        if record_mass and hasattr(m, "strand_links"):
            for lk in m.strand_links.values():
                lk.record_mass = True
                lk.last_mass = None
        if record_energy_tv:
            m._energy_tv = []
        try:
            with self._apply_levers(prompt_len=prompt_len), torch.no_grad(), \
                    torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                kwargs: dict[str, Any] = {"return_hidden": True}
                if strand_ticks is not None:
                    kwargs["strand_ticks"] = strand_ticks
                    kwargs["strand_valid"] = strand_valid
                    kwargs["strand_merge_mid"] = strand_merge_mid
                out = m(ids, **kwargs)
            return out
        finally:
            if record_mass and hasattr(m, "strand_links"):
                for lk in m.strand_links.values():
                    lk.record_mass = False
            if record_energy_tv:
                tv_log = getattr(m, "_energy_tv", None) or []
                m._energy_tv = None
                if tv_log:
                    vals = [float(x[1]) if isinstance(x, (tuple, list)) else float(x) for x in tv_log]
                    self.last_telemetry["energy_tv_mean"] = round(sum(vals) / len(vals), 4)
                    self.last_telemetry["energy_tv_max"] = round(max(vals), 4)
                    self.last_telemetry["energy_tv_by_layer"] = [round(v, 4) for v in vals[:40]]

    def _top_k_from_hidden(self, h_vec: torch.Tensor, k: int = 8) -> tuple[list[dict[str, Any]], float]:
        assert self.lm_head_f32 is not None
        lg = F.linear(h_vec.float(), self.lm_head_f32)
        lp = torch.log_softmax(lg, dim=-1)
        pr = lp.exp()
        ent = float(-(pr * lp.clamp_min(-100.0)).sum().item())
        vals, idxs = pr.topk(k)
        lps = lp[idxs]
        items = []
        for p_v, lp_v, tid in zip(vals.tolist(), lps.tolist(), idxs.tolist()):
            items.append({
                "id": int(tid),
                "token": self.tokenizer.decode([int(tid)]),
                "prob": round(float(p_v), 4),
                "logprob": round(float(lp_v), 3),
            })
        return items, round(ent, 3)

    def generate_fronted(self, prompt: str, *, max_tokens: int = 64, law_name: str = "tsumugi",
                         temperature: Optional[float] = None, min_p: Optional[float] = None,
                         top_p: Optional[float] = None, top_k: Optional[int] = None,
                         repetition_penalty: Optional[float] = None,
                         seed: int = 0, mode: str = "fronted") -> dict[str, Any]:
        """Generate a continuation with per-token fronting weights, link mass, and geometric telemetry."""
        with self.lock:
            if self.model is None:
                raise HTTPException(status_code=503, detail="No model loaded")
            K = self.strand_k
            spec = dict(LAWS.get(law_name, LAWS["tsumugi"]))
            if temperature is not None:
                spec["temperature"] = float(temperature)
            if min_p is not None:
                spec["min_p"] = float(min_p)
            if top_p is not None:
                spec["top_p"] = float(top_p)
            if top_k is not None:
                spec["top_k"] = int(top_k)
            if repetition_penalty is not None:
                spec["repetition_penalty"] = float(repetition_penalty)

            seq = self.tokenizer.encode(prompt, add_special_tokens=False)
            if not seq:
                seq = [self.tokenizer.bos_token_id or 0]
            prompt_len = len(seq)

            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
            t0 = time.perf_counter()

            tokens_out: list[dict[str, Any]] = []
            generated_ids: list[int] = []
            lead_counts = [0] * max(K, 1)
            switches = 0
            prev_lead: Optional[int] = None
            last_hidden_seq: Optional[torch.Tensor] = None

            for step in range(max(1, min(int(max_tokens), 512))):
                is_last_planned = (step == max_tokens - 1)
                if mode == "plain" or K == 0:
                    ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                    o = self._run_forward(ids, prompt_len=prompt_len)
                    h_last = o["hidden"][0, -1]
                    last_hidden_seq = o["hidden"][0]
                    w_list = [1.0] + [0.0] * max(0, K - 1)
                    lead = 0
                else:
                    rows = [(seq, [0] * len(seq))] * K
                    ids, ticks, valid = _make_strand_batch(rows, self.device)
                    o = self._run_forward(
                        ids, strand_ticks=ticks, strand_valid=valid, strand_merge_mid=True,
                        record_mass=is_last_planned, prompt_len=prompt_len,
                    )
                    h_last = o["hidden"][0, len(seq) - 1]
                    last_hidden_seq = o["hidden"][0, :len(seq)]
                    mw = o["merge_w"][0, len(seq) - 1].float().cpu().tolist()
                    w_list = [round(float(x), 4) for x in mw]
                    lead = int(np.argmax(mw))

                assert self.lm_head_f32 is not None
                lg = F.linear(h_last.float(), self.lm_head_f32)
                nxt, ent, top_p_val = _apply_sampling(
                    lg,
                    temperature=spec.get("temperature", 0.75),
                    top_k=int(spec.get("top_k", 0)),
                    top_p=float(spec.get("top_p", 0.0)),
                    min_p=float(spec.get("min_p", 0.0)),
                    repetition_penalty=float(spec.get("repetition_penalty", 1.2)),
                    seen_ids=generated_ids,
                    generator=gen,
                )
                if nxt == self.tokenizer.eos_token_id:
                    # Capture final link mass if we ended early
                    if mode != "plain" and K > 0 and not is_last_planned:
                        rows = [(seq, [0] * len(seq))] * K
                        ids, ticks, valid = _make_strand_batch(rows, self.device)
                        self._run_forward(ids, strand_ticks=ticks, strand_valid=valid,
                                          strand_merge_mid=True, record_mass=True, prompt_len=prompt_len)
                    break

                tok_str = self.tokenizer.decode([nxt])
                tokens_out.append({
                    "id": nxt,
                    "text": tok_str,
                    "lead": lead,
                    "weights": w_list,
                    "entropy": round(ent, 3),
                    "top_prob": round(top_p_val, 3),
                })
                if lead < len(lead_counts):
                    lead_counts[lead] += 1
                if tok_str.strip():
                    if prev_lead is not None and lead != prev_lead:
                        switches += 1
                    prev_lead = lead
                generated_ids.append(nxt)
                seq = seq + [nxt]

            elapsed = time.perf_counter() - t0
            link_mass = self._collect_link_mass() if mode != "plain" and K > 0 else {}
            if link_mass:
                self.last_link_mass = link_mass
            geo = _geometric_metrics(last_hidden_seq) if last_hidden_seq is not None else {}
            self.last_telemetry.update(geo)

            n_gen = len(tokens_out)
            lead_share = [round(c / max(1, n_gen), 3) for c in lead_counts]
            gen_text = "".join(t["text"] for t in tokens_out)
            return {
                "ok": True,
                "mode": mode,
                "prompt": prompt,
                "generated": gen_text,
                "full_text": prompt + gen_text,
                "tokens": tokens_out,
                "n_tokens": n_gen,
                "lead_share": lead_share,
                "switches": switches,
                "elapsed_ms": round(elapsed * 1000.0, 1),
                "tok_per_sec": round(n_gen / max(elapsed, 1e-6), 1),
                "link_mass": link_mass,
                "telemetry": dict(self.last_telemetry),
                "law": spec,
            }

    def run_selves(self, trunk: str, selves_in: list[dict[str, Any]], *,
                   generate_tokens: int = 0, target_self: int = -1,
                   temperature: float = 0.75, repetition_penalty: float = 1.2,
                   seed: int = 0) -> dict[str, Any]:
        """Run K parallel selves with optional shared trunk (tick -1) and per-self texts/ticks."""
        with self.lock:
            if self.model is None:
                raise HTTPException(status_code=503, detail="No model loaded")
            K = self.strand_k
            if K == 0:
                raise HTTPException(status_code=400, detail="Loaded model has no strands")

            trunk_ids = self.tokenizer.encode(trunk, add_special_tokens=False) if trunk else []
            rows: list[tuple[list[int], list[int]]] = []
            raw_texts: list[str] = []
            raw_ticks: list[int] = []
            for k in range(K):
                entry = selves_in[k] if k < len(selves_in) else {"text": "", "tick": 0}
                txt = str(entry.get("text", ""))
                tk = int(entry.get("tick", 0))
                raw_texts.append(txt)
                raw_ticks.append(tk)
                b_ids = self.tokenizer.encode(txt, add_special_tokens=False) if txt else []
                ids_k = list(trunk_ids) + b_ids
                ticks_k = [-1] * len(trunk_ids) + [tk] * len(b_ids)
                rows.append((ids_k, ticks_k))

            t0 = time.perf_counter()
            ids, ticks, valid = _make_strand_batch(rows, self.device)
            o = self._run_forward(ids, strand_ticks=ticks, strand_valid=valid,
                                  strand_merge_mid=False, record_mass=True)
            h = o["hidden"]  # (K, S, D)
            link_mass = self._collect_link_mass()
            self.last_link_mass = link_mass

            # Geometric health across the K parallel final states
            final_vecs = torch.stack([h[k, max(0, len(rows[k][0]) - 1)] for k in range(K)], dim=0)
            self.last_telemetry.update(_geometric_metrics(final_vecs))

            selves_out: list[dict[str, Any]] = []
            for k in range(K):
                n_tok = len(rows[k][0])
                if n_tok == 0:
                    selves_out.append({
                        "self": k, "text": raw_texts[k], "tick": raw_ticks[k],
                        "n_tokens": 0, "top_k": [], "entropy": 0.0, "generated": "",
                    })
                else:
                    topk, ent = self._top_k_from_hidden(h[k, n_tok - 1], k=8)
                    selves_out.append({
                        "self": k, "text": raw_texts[k], "tick": raw_ticks[k],
                        "n_tokens": n_tok, "top_k": topk, "entropy": ent, "generated": "",
                    })

            # Optional autoregressive continuation for either one target_self or all active selves
            gen_steps = max(0, min(int(generate_tokens), 96))
            if gen_steps > 0:
                gen = torch.Generator(device=self.device)
                gen.manual_seed(int(seed))
                active = [target_self] if (0 <= target_self < K and len(rows[target_self][0]) > 0) \
                    else [k for k in range(K) if len(rows[k][0]) > 0]
                cur_rows = [(list(i_), list(t_)) for i_, t_ in rows]
                gen_buf: dict[int, list[int]] = {k: [] for k in active}
                done: set[int] = set()
                for _ in range(gen_steps):
                    if len(done) == len(active):
                        break
                    ids_s, ticks_s, valid_s = _make_strand_batch(cur_rows, self.device)
                    o_s = self._run_forward(ids_s, strand_ticks=ticks_s, strand_valid=valid_s,
                                            strand_merge_mid=False, record_mass=False)
                    h_s = o_s["hidden"]
                    assert self.lm_head_f32 is not None
                    for k in active:
                        if k in done:
                            continue
                        pos = len(cur_rows[k][0]) - 1
                        lg = F.linear(h_s[k, pos].float(), self.lm_head_f32)
                        nxt, _, _ = _apply_sampling(
                            lg, temperature=temperature, repetition_penalty=repetition_penalty,
                            seen_ids=gen_buf[k], generator=gen,
                        )
                        if nxt == self.tokenizer.eos_token_id:
                            done.add(k)
                            continue
                        gen_buf[k].append(nxt)
                        next_tk = cur_rows[k][1][-1] if cur_rows[k][1] else raw_ticks[k]
                        cur_rows[k][0].append(nxt)
                        cur_rows[k][1].append(next_tk)
                for k in active:
                    selves_out[k]["generated"] = self.tokenizer.decode(gen_buf[k])

            elapsed = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": True,
                "trunk": trunk,
                "selves": selves_out,
                "link_mass": link_mass,
                "telemetry": dict(self.last_telemetry),
                "elapsed_ms": round(elapsed, 1),
            }

    def compare_lesions(self, prompt: str, *, max_tokens: int = 36, seed: int = 0,
                        law_name: str = "tsumugi", temperature: Optional[float] = None) -> dict[str, Any]:
        """Run 4-way causal comparison: Plain trunk vs Fronted Live vs Links Cut vs Deltas Off."""
        # Save and restore live flags cleanly
        with self.lock:
            saved_cut = self.strand_cut
            saved_dlt = self.strand_delta_off
        results: dict[str, Any] = {}
        try:
            # 1. Plain (no strand ticks)
            results["plain"] = self.generate_fronted(
                prompt, max_tokens=max_tokens, law_name=law_name,
                temperature=temperature, seed=seed, mode="plain",
            )
            # 2. Fronted Live
            with self.lock:
                self.strand_cut = False
                self.strand_delta_off = False
                self._sync_strands_to_model()
            results["live"] = self.generate_fronted(
                prompt, max_tokens=max_tokens, law_name=law_name,
                temperature=temperature, seed=seed, mode="fronted",
            )
            # 3. Links Cut
            with self.lock:
                self.strand_cut = True
                self.strand_delta_off = False
                self._sync_strands_to_model()
            results["cut"] = self.generate_fronted(
                prompt, max_tokens=max_tokens, law_name=law_name,
                temperature=temperature, seed=seed, mode="fronted",
            )
            # 4. Deltas Off (links live)
            with self.lock:
                self.strand_cut = False
                self.strand_delta_off = True
                self._sync_strands_to_model()
            results["no_deltas"] = self.generate_fronted(
                prompt, max_tokens=max_tokens, law_name=law_name,
                temperature=temperature, seed=seed, mode="fronted",
            )
        finally:
            with self.lock:
                self.strand_cut = saved_cut
                self.strand_delta_off = saved_dlt
                self._sync_strands_to_model()
        return {"ok": True, "prompt": prompt, "runs": results}

    def _egv_cache_file(self, site: int) -> Path:
        safe_rev = "".join(c if c.isalnum() or c in "-_" else "_" for c in (self.revision or "main"))
        return EGV_DIR / f"egv_{safe_rev}_L{site}.npz"

    def _try_load_cached_egv(self, site: Optional[int] = None) -> bool:
        target_site = site if site is not None else self.egv_site
        path = self._egv_cache_file(target_site)
        if not path.exists():
            # Try any cached bank for this revision
            safe_rev = "".join(c if c.isalnum() or c in "-_" else "_" for c in (self.revision or "main"))
            cands = sorted(EGV_DIR.glob(f"egv_{safe_rev}_L*.npz"))
            if not cands:
                self.egv_vectors = {}
                self.egv_norms = {}
                self.egv_bank_path = ""
                self.egv_meta = {}
                return False
            path = cands[0]
        data = np.load(path, allow_pickle=True)
        vecs: dict[str, torch.Tensor] = {}
        norms: dict[int, float] = {}
        meta: dict[str, Any] = {}
        for k in data.files:
            if k.startswith("median_norm_L"):
                norms[int(k[len("median_norm_L"):])] = float(data[k])
            elif k == "meta_json":
                meta = json.loads(str(data[k].item()))
            elif k.startswith("vec_"):
                vecs[k[4:]] = torch.tensor(data[k], dtype=torch.float32, device=self.device)
        self.egv_vectors = vecs
        self.egv_norms = norms
        self.egv_site = int(meta.get("site", target_site))
        self.egv_bank_path = str(path)
        self.egv_meta = meta
        return True

    def build_egv_bank(self, *, site: int = 18, n_seqs: int = 12, seq_len: int = 40) -> dict[str, Any]:
        """Compute Kotodama Entropy-Gradient Steering Vectors (V7, Vrepperp, Vmargin, Veos) live on GPU.

        Matches ``scripts/steer/build_egv.py``:
          g_F = mean ∂F/∂h at layer ``site`` (after attn_sublayer)
          U   = eigenvectors of Cov(h) at ranks [16, 256)
          V_F = unit(U U^T g_F), with Gram-Schmidt orthogonalization against V7 (entropy).
        """
        with self.lock:
            if self.model is None:
                raise HTTPException(status_code=503, detail="No model loaded")
            m = self.model
            n_layers = m.config.num_layers
            site = max(1, min(int(site), n_layers - 2))
            t0 = time.perf_counter()

            seed_prompts = [
                "The lighthouse keeper opened the door and",
                "In the quiet library at the edge of town,",
                "She folded the letter twice before placing it",
                "Three hours before dawn, the radio crackled with",
                "Nobody in the village remembered who built the",
                "When the train finally crossed the iron bridge,",
                "He traced the faded ink along the margin of",
                "There are three things you should know before",
                "The clockmaker paused, holding the brass gear up",
                "Across the harbor, a single lantern swung in",
                "By the time the storm reached the valley,",
                "Every winter the river froze in a different",
                "Inside the cedar box lay two keys and",
                "At the corner table, two strangers were arguing",
                "The astronomer adjusted the lens and stared at",
                "Once the last ferry departed, the island grew",
            ]
            prompts = seed_prompts[: max(4, min(int(n_seqs), len(seed_prompts)))]
            gen = torch.Generator(device=self.device)
            gen.manual_seed(20261024)

            # 1. Sample continuations on the plain trunk (fast, clean, reproducible)
            seqs: list[tuple[list[int], int]] = []
            for p in prompts:
                toks = self.tokenizer.encode(p, add_special_tokens=False)
                p_len = len(toks)
                for _ in range(seq_len):
                    ids = torch.tensor([toks], dtype=torch.long, device=self.device)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        h = m(ids, return_hidden=True)["hidden"][0, -1]
                    assert self.lm_head_f32 is not None
                    lg = F.linear(h.float(), self.lm_head_f32)
                    nxt, _, _ = _apply_sampling(lg, temperature=0.9, repetition_penalty=1.0, generator=gen)
                    if nxt == self.tokenizer.eos_token_id:
                        break
                    toks.append(nxt)
                if len(toks) > p_len + 4:
                    seqs.append((toks, p_len))

            # 2. Collect hidden states at site & downstream block boundaries for median norms + Cov(h)
            boundaries = [s for s, _ in getattr(m, "_attn_res_block_ranges", [(0, n_layers)])]
            norm_layers = sorted({site, *compute_steer_points(site, boundaries, n_layers)})
            h_samples: list[torch.Tensor] = []
            layer_norms_acc: dict[int, list[float]] = {l: [] for l in norm_layers}

            for toks, p_len in seqs:
                ids = torch.tensor([toks], dtype=torch.long, device=self.device)
                captured: dict[int, torch.Tensor] = {}
                saved = []
                for lyr in norm_layers:
                    blk = m.layers[lyr]
                    orig = blk.attn_sublayer
                    saved.append((blk, blk.__dict__.get("attn_sublayer")))

                    def _cap(fn, lid):
                        def w(self_blk, *a, **kw):
                            out = fn(*a, **kw)
                            captured[lid] = out.detach()
                            return out
                        return w
                    blk.attn_sublayer = types.MethodType(_cap(orig, lyr), blk)
                try:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        m(ids, return_hidden=True)
                finally:
                    for blk, prev in saved:
                        if prev is None:
                            blk.__dict__.pop("attn_sublayer", None)
                        else:
                            blk.attn_sublayer = prev

                for lyr in norm_layers:
                    if lyr in captured:
                        g_slice = captured[lyr][0, p_len:].float()
                        layer_norms_acc[lyr].extend(g_slice.norm(dim=-1).cpu().tolist())
                        if lyr == site:
                            h_samples.append(g_slice.cpu())

            H = torch.cat(h_samples, dim=0)  # (N_tok, D)
            Hc = H - H.mean(dim=0, keepdim=True)
            # SVD on (N_tok, D) gives top eigenvectors of Cov(h) fast
            _, S_vals, Vh = torch.linalg.svd(Hc, full_matrices=False)
            lo = min(16, max(0, Vh.shape[0] - 8))
            hi = min(256, Vh.shape[0])
            U = Vh[lo:hi].T.to(self.device)  # (D, band_dim)
            median_norms = {l: float(np.median(v)) if v else 1.0 for l, v in layer_norms_acc.items()}

            # 3. Compute downstream gradients ∂F/∂h at site for entropy, selfrep, margin, eos
            D = m.config.hidden_size
            grad_sums = {k: torch.zeros(D, dtype=torch.float32, device=self.device)
                         for k in ("entropy", "selfrep", "margin", "eos")}
            eos_id = self.tokenizer.eos_token_id or 0
            W_head = m.get_lm_head_weight()

            for toks, p_len in seqs:
                ids = torch.tensor([toks], dtype=torch.long, device=self.device)
                blk = m.layers[site]
                orig = blk.attn_sublayer
                prev = blk.__dict__.get("attn_sublayer")
                leaf_box: list[torch.Tensor] = []

                def _leaf_wrap(self_blk, *a, **kw):
                    out = orig(*a, **kw)
                    leaf = out.detach().float().requires_grad_(True)
                    leaf_box.append(leaf)
                    return leaf.to(out.dtype)

                blk.attn_sublayer = types.MethodType(_leaf_wrap, blk)
                try:
                    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        out_d = m(ids, return_hidden=True)
                        h_final = out_d["hidden"][0, p_len:-1].float()
                        logits = F.linear(h_final, W_head.float())
                        logp = F.log_softmax(logits, dim=-1)
                        probs = logp.exp()

                        # Functionals
                        f_entropy = -(probs * logp).sum(dim=-1).mean()
                        top2 = logp.topk(2, dim=-1).values
                        f_margin = (top2[:, 0] - top2[:, 1]).mean()
                        f_eos = logp[:, eos_id].mean()

                        # selfrep: probability mass on generated-so-far tokens (excluding prompt)
                        gen_toks = toks[p_len:]
                        selfrep_terms = []
                        seen_gen: set[int] = set()
                        for t_i in range(min(probs.shape[0], len(gen_toks) - 1)):
                            seen_gen.add(gen_toks[t_i])
                            idx_t = torch.tensor(list(seen_gen), device=self.device, dtype=torch.long)
                            selfrep_terms.append(probs[t_i, idx_t].sum())
                        f_selfrep = torch.stack(selfrep_terms).mean() if selfrep_terms else f_entropy * 0.0

                        leaf = leaf_box[0]
                        funcs = [("entropy", f_entropy), ("selfrep", f_selfrep),
                                 ("margin", f_margin), ("eos", f_eos)]
                        for idx_f, (fname, fval) in enumerate(funcs):
                            g = torch.autograd.grad(
                                fval, leaf, retain_graph=(idx_f < len(funcs) - 1), allow_unused=True
                            )[0]
                            if g is not None:
                                grad_sums[fname] += g[0, p_len:-1].mean(dim=0).detach().float()
                finally:
                    if prev is None:
                        blk.__dict__.pop("attn_sublayer", None)
                    else:
                        blk.attn_sublayer = prev

            def _proj_unit(g_raw: torch.Tensor) -> torch.Tensor:
                v = U @ (U.T @ g_raw)
                return v / v.norm().clamp_min(1e-12)

            v7 = _proj_unit(grad_sums["entropy"])
            vrep_raw = _proj_unit(grad_sums["selfrep"])
            cos_rep_v7 = float((vrep_raw * v7).sum().item())
            vrep_perp = vrep_raw - cos_rep_v7 * v7
            vrep_perp = vrep_perp / vrep_perp.norm().clamp_min(1e-12)

            vmargin_raw = _proj_unit(grad_sums["margin"])
            vmargin = vmargin_raw - (vmargin_raw * v7).sum() * v7
            vmargin = vmargin / vmargin.norm().clamp_min(1e-12)

            veos_raw = _proj_unit(grad_sums["eos"])
            veos = veos_raw - (veos_raw * v7).sum() * v7
            veos = veos / veos.norm().clamp_min(1e-12)

            vecs = {"V7": v7, "Vrepperp": vrep_perp, "Vmargin": vmargin, "Veos": veos}
            elapsed = round(time.perf_counter() - t0, 2)
            meta = {
                "site": site,
                "revision": self.revision,
                "n_seqs": len(seqs),
                "n_tokens": int(H.shape[0]),
                "eigenband": [int(lo), int(hi)],
                "cos_Vrep_V7": round(cos_rep_v7, 4),
                "build_s": elapsed,
                "vectors": list(vecs.keys()),
            }
            save_dict: dict[str, Any] = {"meta_json": np.array(json.dumps(meta))}
            for k, v in vecs.items():
                save_dict[f"vec_{k}"] = v.detach().cpu().numpy()
            for lyr, nm in median_norms.items():
                save_dict[f"median_norm_L{lyr}"] = np.array(nm, dtype=np.float32)

            out_path = self._egv_cache_file(site)
            np.savez(out_path, **save_dict)

            self.egv_vectors = vecs
            self.egv_norms = median_norms
            self.egv_site = site
            self.egv_bank_path = str(out_path)
            self.egv_meta = meta
            return {"ok": True, "path": str(out_path), "meta": meta, "norms": median_norms}

    def set_levers(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if payload.get("reset"):
                self.lever_doses = {}
                self.act_clamp = None
            if "doses" in payload and isinstance(payload["doses"], dict):
                self.lever_doses = {str(k): float(v) for k, v in payload["doses"].items()
                                    if abs(float(v)) >= 1e-6}
            if "rule" in payload and payload["rule"] in ("K", "N", "S"):
                self.lever_rule = str(payload["rule"])
            if "span" in payload and payload["span"] in ("decode", "uniform"):
                self.lever_span = str(payload["span"])
            if "act_clamp" in payload:
                self.act_clamp = payload["act_clamp"]
            return self._state_unlocked()

    def _state_unlocked(self) -> dict[str, Any]:
        m = self.model
        vram_mb = round(torch.cuda.memory_allocated(self.device) / (1024 * 1024), 1) \
            if self.device.type == "cuda" else 0.0
        cfg = m.config if m is not None else None
        boundaries = [s for s, _ in getattr(m, "_attn_res_block_ranges", [])] if m is not None else []
        return {
            "ok": True,
            "loaded": m is not None,
            "model_ref": self.model_ref,
            "revision": self.revision,
            "revisions": list(REVISIONS),
            "local_models": list_local_checkpoints(),
            "self_names": list(self.self_names),
            "device": str(self.device),
            "vram_mb": vram_mb,
            "load_ms": self.load_ms,
            "arch": {
                "num_layers": cfg.num_layers if cfg else 0,
                "hidden_size": cfg.hidden_size if cfg else 0,
                "intermediate_size": cfg.intermediate_size if cfg else 0,
                "strand_k": int(cfg.strand_k or 0) if cfg else 0,
                "strand_k_grown": int(cfg.strand_k_grown or 0) if cfg else 0,
                "strand_band_start": int(cfg.strand_band_start or 0) if cfg else 0,
                "strand_merge_layer": int(cfg.strand_merge_layer or 0) if cfg else 0,
                "strand_link_layers": list(cfg.strand_link_layers) if (cfg and cfg.strand_link_layers) else [],
                "strand_delta_rank": int(cfg.strand_delta_rank or 0) if cfg else 0,
                "attn_res_boundaries": boundaries,
                "energy_steps": int(cfg.attn_res_energy_steps or 0) if cfg else 0,
                "energy_rank": int(cfg.attn_res_energy_rank or 0) if cfg else 0,
            },
            "strands": {
                "mix": self.mix,
                "present": self.present,
                "strand_cut": self.strand_cut,
                "strand_delta_off": self.strand_delta_off,
                "strand_hear": self.strand_hear,
                "value_off": self.value_off,
            },
            "levers": {
                "bank_loaded": bool(self.egv_vectors),
                "bank_path": self.egv_bank_path,
                "site": self.egv_site,
                "available_vectors": sorted(self.egv_vectors.keys()),
                "doses": dict(self.lever_doses),
                "rule": self.lever_rule,
                "span": self.lever_span,
                "meta": dict(self.egv_meta),
                "act_clamp": self.act_clamp,
            },
            "laws": LAWS,
            "link_mass": self.last_link_mass,
            "telemetry": dict(self.last_telemetry),
        }

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            return self._state_unlocked()


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="Braid Serve", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
ENGINE: Optional[BraidEngine] = None


class LoadReq(BaseModel):
    revision: Optional[str] = None
    ref: Optional[str] = None


class GenerateReq(BaseModel):
    prompt: str
    max_tokens: int = 64
    law: str = "tsumugi"
    temperature: Optional[float] = None
    min_p: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    seed: int = 0
    mode: str = "fronted"  # fronted | plain


class SelvesReq(BaseModel):
    trunk: str = ""
    selves: list[dict[str, Any]] = Field(default_factory=list)
    generate_tokens: int = 0
    target_self: int = -1
    temperature: float = 0.75
    repetition_penalty: float = 1.2
    seed: int = 0


class CompareReq(BaseModel):
    prompt: str
    max_tokens: int = 36
    law: str = "tsumugi"
    temperature: Optional[float] = None
    seed: int = 0


class EgvBuildReq(BaseModel):
    site: int = 18
    n_seqs: int = 12
    seq_len: int = 40


class OaiCompletionReq(BaseModel):
    model: str = "kotodama-strands-500m"
    prompt: str
    max_tokens: int = 64
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    seed: int = 0


class OaiChatReq(BaseModel):
    model: str = "kotodama-strands-500m"
    messages: list[dict[str, Any]]
    max_tokens: int = 96
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    seed: int = 0


@app.get("/health")
def health() -> dict[str, Any]:
    assert ENGINE is not None
    st_d = ENGINE.get_state()
    return {
        "ok": st_d["loaded"],
        "status": "ok" if st_d["loaded"] else "loading",
        "revision": st_d["revision"],
        "strand_k": st_d["arch"]["strand_k"],
        "vram_mb": st_d["vram_mb"],
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    assert ENGINE is not None
    st_d = ENGINE.get_state()
    return {
        "object": "list",
        "data": [{
            "id": f"kotodama-strands-500m@{st_d['revision'] or 'main'}",
            "object": "model",
            "owned_by": "anima-research",
            "strand_k": st_d["arch"]["strand_k"],
        }],
    }


@app.get("/v1/state")
def get_state() -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.get_state()


@app.get("/v1/strands/state")
def get_strands_state() -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.get_state()


@app.post("/v1/strands/state")
def post_strands_state(payload: dict[str, Any]) -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.set_strands_state(payload)


@app.post("/v1/model/load")
def post_model_load(req: LoadReq) -> dict[str, Any]:
    assert ENGINE is not None
    if req.ref:
        ref = req.ref
    else:
        rev = (req.revision or "main").strip()
        if rev.startswith("local:"):
            local_dir = CHECKPOINTS_DIR / rev[len("local:"):]
            if not local_dir.is_dir():
                raise HTTPException(status_code=404, detail=f"Local checkpoint not found: {rev}")
            ref = str(local_dir)
        elif (CHECKPOINTS_DIR / rev).is_dir() and (CHECKPOINTS_DIR / rev / "model.safetensors").exists():
            ref = str(CHECKPOINTS_DIR / rev)
        else:
            ref = f"hf:{DEFAULT_REPO}" if rev == "main" else f"hf:{DEFAULT_REPO}@{rev}"
    return ENGINE.load_model(ref)


# ── Background Grow Job Manager ──────────────────────────────────────────────

class GrowJobManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.cancel_ev = threading.Event()
        self.state: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "step": 0,
            "total": 0,
            "loss": None,
            "vram_mb": 0.0,
            "elapsed_s": 0.0,
            "message": "Ready to grow new selves.",
            "history": [],
            "result": None,
            "error": "",
        }

    def start(self, req_dict: dict[str, Any], device_str: str) -> dict[str, Any]:
        with self.lock:
            if self.state["running"]:
                raise HTTPException(status_code=409, detail="A grow job is already running")
            self.cancel_ev.clear()
            self.state = {
                "running": True,
                "stage": "starting",
                "step": 0,
                "total": 1,
                "loss": None,
                "vram_mb": 0.0,
                "elapsed_s": 0.0,
                "message": "Starting braid-grow…",
                "history": [],
                "result": None,
                "error": "",
            }

            selves_specs = []
            for item in req_dict.get("new_selves", []):
                raw_paths = item.get("paths", [])
                if isinstance(raw_paths, str):
                    raw_paths = [x.strip() for x in raw_paths.split(",") if x.strip()]
                selves_specs.append(_bg.NewSelfSpec(
                    name=str(item.get("name", "NewSelf")).strip() or "NewSelf",
                    paths=list(raw_paths),
                    text=str(item.get("text", "")),
                ))

            base_spec = str(req_dict.get("base", "main")).strip()
            if base_spec.startswith("local:"):
                base_spec = base_spec[len("local:"):]

            gcfg = _bg.GrowConfig(
                base_ref=base_spec,
                output_name=str(req_dict.get("output_name", "custom-grow")).strip() or "custom-grow",
                mode=str(req_dict.get("mode", "domain")),
                memory_policy=str(req_dict.get("memory_policy", "shared")),
                new_selves=selves_specs,
                scene_script=str(req_dict.get("scene_script", "")),
                stage1_steps=int(req_dict.get("stage1_steps", 80)),
                stage2_steps=int(req_dict.get("stage2_steps", 60)),
                lr=float(req_dict.get("lr", 3e-4)),
                stage2_lr=float(req_dict.get("stage2_lr", 1.5e-4)),
                seq_len=int(req_dict.get("seq_len", 256)),
                seed=int(req_dict.get("seed", 42)),
                row_init=str(req_dict.get("row_init", "mean")),
                device=device_str,
            )

            def _on_progress(d: dict[str, Any]) -> None:
                with self.lock:
                    self.state["stage"] = d["stage"]
                    self.state["step"] = d["step"]
                    self.state["total"] = d["total"]
                    self.state["loss"] = d["loss"]
                    self.state["vram_mb"] = d["vram_mb"]
                    self.state["elapsed_s"] = d["elapsed_s"]
                    self.state["message"] = d["message"]
                    if d["loss"] is not None:
                        hist = self.state["history"]
                        hist.append({"stage": d["stage"], "step": d["step"], "loss": d["loss"]})
                        if len(hist) > 200:
                            del hist[:len(hist) - 200]

            def _worker() -> None:
                try:
                    res = _bg.run_grow(gcfg, progress_cb=_on_progress, cancel_check=self.cancel_ev.is_set)
                    with self.lock:
                        self.state["running"] = False
                        self.state["result"] = res
                        if res.get("cancelled"):
                            self.state["stage"] = "cancelled"
                            self.state["message"] = "Grow job cancelled."
                except Exception as exc:
                    with self.lock:
                        self.state["running"] = False
                        self.state["stage"] = "error"
                        self.state["error"] = str(exc)
                        self.state["message"] = f"Error: {exc}"

            self.thread = threading.Thread(target=_worker, daemon=True)
            self.thread.start()
            return dict(self.state)

    def status(self) -> dict[str, Any]:
        with self.lock:
            out = dict(self.state)
            out["local_models"] = list_local_checkpoints()
            return out

    def cancel(self) -> dict[str, Any]:
        self.cancel_ev.set()
        return self.status()


GROW_MGR = GrowJobManager()


@app.get("/v1/models/local")
def get_local_models() -> dict[str, Any]:
    return {"ok": True, "local_models": list_local_checkpoints()}


@app.delete("/v1/models/local/{name}")
def delete_local_model(name: str) -> dict[str, Any]:
    import shutil
    safe = Path(name).name
    target = CHECKPOINTS_DIR / safe
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {safe}")
    shutil.rmtree(target)
    return {"ok": True, "deleted": safe, "local_models": list_local_checkpoints()}


@app.post("/v1/grow/start")
def post_grow_start(payload: dict[str, Any]) -> dict[str, Any]:
    assert ENGINE is not None
    return GROW_MGR.start(payload, str(ENGINE.device))


@app.get("/v1/grow/status")
def get_grow_status() -> dict[str, Any]:
    return GROW_MGR.status()


@app.post("/v1/grow/cancel")
def post_grow_cancel() -> dict[str, Any]:
    return GROW_MGR.cancel()


@app.post("/v1/strands/generate")
def post_generate(req: GenerateReq) -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.generate_fronted(
        req.prompt,
        max_tokens=req.max_tokens,
        law_name=req.law,
        temperature=req.temperature,
        min_p=req.min_p,
        top_p=req.top_p,
        top_k=req.top_k,
        repetition_penalty=req.repetition_penalty,
        seed=req.seed,
        mode=req.mode,
    )


@app.post("/v1/strands/selves")
def post_selves(req: SelvesReq) -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.run_selves(
        req.trunk,
        req.selves,
        generate_tokens=req.generate_tokens,
        target_self=req.target_self,
        temperature=req.temperature,
        repetition_penalty=req.repetition_penalty,
        seed=req.seed,
    )


@app.post("/v1/strands/compare")
def post_compare(req: CompareReq) -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.compare_lesions(
        req.prompt,
        max_tokens=req.max_tokens,
        seed=req.seed,
        law_name=req.law,
        temperature=req.temperature,
    )


@app.post("/v1/egv/build")
def post_egv_build(req: EgvBuildReq) -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.build_egv_bank(site=req.site, n_seqs=req.n_seqs, seq_len=req.seq_len)


@app.get("/v1/levers")
def get_levers() -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.get_state()["levers"]


@app.post("/v1/levers")
def post_levers(payload: dict[str, Any]) -> dict[str, Any]:
    assert ENGINE is not None
    return ENGINE.set_levers(payload)


@app.post("/v1/completions")
def oai_completions(req: OaiCompletionReq) -> dict[str, Any]:
    assert ENGINE is not None
    res = ENGINE.generate_fronted(
        req.prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        seed=req.seed,
    )
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "text": res["generated"],
            "finish_reason": "length",
        }],
        "braid": {
            "lead_share": res["lead_share"],
            "switches": res["switches"],
            "tok_per_sec": res["tok_per_sec"],
        },
    }


@app.post("/v1/chat/completions")
def oai_chat_completions(req: OaiChatReq) -> dict[str, Any]:
    assert ENGINE is not None
    lines = []
    for msg in req.messages:
        role = str(msg.get("role", "user")).capitalize()
        content = str(msg.get("content", ""))
        lines.append(f"{role}: {content}")
    lines.append("Assistant:")
    prompt = "\n".join(lines)
    res = ENGINE.generate_fronted(
        prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        seed=req.seed,
    )
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": res["generated"].strip()},
            "finish_reason": "length",
        }],
        "braid": {
            "lead_share": res["lead_share"],
            "switches": res["switches"],
            "tok_per_sec": res["tok_per_sec"],
        },
    }


def main() -> None:
    global ENGINE
    p = argparse.ArgumentParser(description="Braid Serve — Kotodama Strands & EGV GPU Server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--revision", default="main", help="main | shared | private | trunk | ctrl")
    p.add_argument("--model", default="", help="Override full ckpt ref (e.g. hf:LuxiaSL/kotodama-strands-500m@shared)")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    ENGINE = BraidEngine(device_str=args.device)
    ref = args.model or (f"hf:{DEFAULT_REPO}" if args.revision == "main" else f"hf:{DEFAULT_REPO}@{args.revision}")
    print(f"[braid-serve] Loading {ref} on {args.device}...", flush=True)
    st_d = ENGINE.load_model(ref)
    print(
        f"[braid-serve] Ready: rev={st_d['revision']} K={st_d['arch']['strand_k']} "
        f"layers={st_d['arch']['num_layers']} vram={st_d['vram_mb']} MiB ({st_d['load_ms']} ms)",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
