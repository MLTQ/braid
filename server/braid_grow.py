#!/usr/bin/env python3
"""Braid Grow — Two-stage trainer for growing new selves onto Kotodama Strands checkpoints.

Supports two workflows on a single GPU (e.g. RTX 4090):
  1. Domain Specialists (e.g. Financial & Physics textbooks in PDF/MD/TXT):
       * Stage 1 (Private Identity): freeze trunk, links, and existing selves; train only *_grow
         private deltas + strand_embed_grow with strand_cut=True.
       * Stage 2 (Join the Room): keep existing selves' private deltas frozen; unfreeze strand_links
         and strand_merge on cross-self lookup episodes + fronted routing episodes with replay.
  2. Novel Character Casts:
       * Per-character POV/voice files train each character's private band in Stage 1.
       * Optional multi-character scene scripts ("Name: dialogue" + narrator blocks) are parsed
         directly onto the Strands tick clock (narrator -> tick -1 trunk, turns -> tick 0,1,2...)
         for Stage 2 inter-character link training under "shared" or "private" memory policy.

Outputs a native Kotodama HF-layout directory under ``checkpoints/<name>/``
(model.safetensors, config.json, aliases.json, braid_meta.json) that Braid can hot-load immediately.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer

from kotodama import ckpt, presets
from kotodama.model import strands as st
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

PAD_TICK = 2**30
DEFAULT_REPO = "LuxiaSL/kotodama-strands-500m"
CHECKPOINTS_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
TEXT_CACHE_DIR = Path(__file__).resolve().parents[1] / "cache" / "extracted_text"
TEXT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Fast SDPA link path during variable-length micro-batch training on SM89/SM75
_ORIG_JOINT_BLOCK_MASK = st.joint_block_mask
_ORIG_FLEX_BLOCK_MASK = st.flex_block_mask
_ORIG_LINK_FORWARD = st.StrandLink.forward


def _enable_sdpa_links() -> None:
    st.joint_block_mask = lambda *a, **kw: None
    st.flex_block_mask = lambda *a, **kw: None

    def _fast_fwd(self: st.StrandLink, *args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("impl", "auto") == "auto":
            kwargs["impl"] = "sdpa"
        return _ORIG_LINK_FORWARD(self, *args, **kwargs)

    st.StrandLink.forward = _fast_fwd


# Built-in general English replay snippets so StrandMerge preserves S0..S4 routing on general text
GENERAL_REPLAY_TEXTS: tuple[str, ...] = (
    "The lighthouse keeper opened the heavy iron door and stepped out into the salt wind. Below the cliff, "
    "the harbor lights flickered between waves as the midnight ferry rounded the headland.",
    "\"You promised you wouldn't tell anyone,\" she said quietly. He set his coffee mug down on the wooden "
    "table and looked away. \"I didn't tell anyone. They figured it out on their own.\"",
    "Across the valley, early frost had settled over the orchard grass. Every autumn the village gathered "
    "near the stone bridge to trade apples, cider, and stories from the road.",
    "In software engineering, choosing clear data structures early prevents entire classes of state bugs. "
    "When modules communicate through explicit schemas, testing and refactoring become far simpler.",
    "Yesterday afternoon I walked through the old quarter looking at the brick townhouses and wondering how "
    "many generations had lived behind those narrow green shutters.",
    "Just saw the strangest sunset over the highway, bright copper clouds stretching edge to edge. Anyone else "
    "catch that before the rain hit? #weather #evening",
    "The committee reviewed three proposals before voting to restore the public library's east wing. Local "
    "historians noted that the original reading room had stood untouched since 1914.",
    "Silver rain fell softly across the empty courtyard, turning every flagstone into a dark mirror while "
    "lanterns swayed along the eaves.",
)


# ── Text extraction (Fast cached PyMuPDF / MD / TXT / JSONL / Dir) ────────────


def _cache_key(path: Path) -> Path:
    import hashlib
    st_info = path.stat()
    sig = f"{path.resolve()}|{st_info.st_size}|{st_info.st_mtime_ns}".encode("utf-8")
    return TEXT_CACHE_DIR / (hashlib.sha1(sig).hexdigest()[:16] + ".txt")


def _read_single_file(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pdf":
        cpath = _cache_key(path)
        if cpath.exists():
            return cpath.read_text(encoding="utf-8", errors="replace")
        import pymupdf  # type: ignore

        pymupdf.TOOLS.mupdf_display_errors(False)
        with pymupdf.open(str(path)) as doc:
            pages = [page.get_text("text", sort=True) for page in doc]
        txt = "\n\n".join(p.strip() for p in pages if p and p.strip())
        try:
            tmp = cpath.with_suffix(".tmp")
            tmp.write_text(txt, encoding="utf-8")
            os.replace(tmp, cpath)
        except Exception:
            pass
        return txt
    if suf == ".jsonl":
        parts = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                txt = obj.get("text") or obj.get("content") or obj.get("body") or ""
                if txt:
                    parts.append(str(txt))
            except Exception:
                continue
        return "\n\n".join(parts)
    return path.read_text(encoding="utf-8", errors="replace")


def load_corpus_texts(paths: list[str], inline_text: str = "", *,
                      progress_cb: Optional[Callable[[int, int, str], None]] = None,
                      cancel_check: Optional[Callable[[], bool]] = None) -> list[str]:
    """Load documents from files, directories (recursive PDF/MD/TXT/TEX/JSONL), and inline text.

    Ignores dotfiles/dotdirs (including macOS AppleDouble ``._*`` files and ``__MACOSX``), caches
    extracted PDF text on disk, emits per-file progress, and skips unreadable files with a warning.
    """
    exts = {".pdf", ".md", ".txt", ".tex", ".rst", ".jsonl"}

    def _is_hidden(fp: Path, root: Path) -> bool:
        try:
            rel_parts = fp.relative_to(root).parts
        except ValueError:
            rel_parts = (fp.name,)
        return any(part.startswith(".") or part == "__MACOSX" for part in rel_parts)

    files: list[Path] = []
    for raw in paths:
        raw = raw.strip()
        if not raw:
            continue
        p = Path(raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Input path not found: {p}")
        if p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in exts and not _is_hidden(fp, p):
                    files.append(fp)
        else:
            if not p.name.startswith("."):
                files.append(p)

    docs: list[str] = []
    total = len(files)
    for idx, fp in enumerate(files, 1):
        if cancel_check and cancel_check():
            break
        if progress_cb is not None:
            progress_cb(idx, total, fp.name)
        try:
            txt = _read_single_file(fp).strip()
            if txt:
                docs.append(txt)
        except Exception as exc:
            print(f"[braid-grow] skipping unreadable file {fp}: {exc}", flush=True)

    if inline_text and inline_text.strip():
        docs.append(inline_text.strip())
    return docs


def chunk_token_ids(docs: list[str], tok: Any, seq_len: int = 256, stride: Optional[int] = None
                    ) -> list[list[int]]:
    """Tokenize documents into training sequences of length up to ``seq_len``."""
    eos = tok.eos_token_id
    all_ids: list[int] = []
    for d in docs:
        ids = tok.encode(d, add_special_tokens=False)
        if ids:
            all_ids.extend(ids)
            if eos is not None:
                all_ids.append(int(eos))
    if not all_ids:
        return []
    if len(all_ids) <= seq_len:
        return [all_ids]
    step = stride if stride is not None else max(32, seq_len // 2)
    chunks: list[list[int]] = []
    for start in range(0, max(1, len(all_ids) - 16), step):
        seg = all_ids[start : start + seq_len]
        if len(seg) >= 24:
            chunks.append(seg)
        if start + seq_len >= len(all_ids):
            break
    return chunks


# ── Novel scene script parser (Name: dialogue + narrator trunk) ───────────────

_SPEAKER_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _.'-]{0,28}):\s*(.+)$")


def parse_character_scenes(script_text: str, self_names: list[str]) -> list[dict[str, Any]]:
    """Parse multi-character scripts separated by '---' or blank-line scene headers into tick episodes.

    Returns list of ``{"trunk": str, "turns": [(self_idx, text, tick), ...]}``.
    """
    name_to_idx = {n.strip().lower(): i for i, n in enumerate(self_names)}
    raw_scenes = re.split(r"\n\s*---+\s*\n", script_text.strip())
    episodes: list[dict[str, Any]] = []
    for block in raw_scenes:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        trunk_lines: list[str] = []
        turns: list[tuple[int, str, int]] = []
        tick = 0
        for ln in lines:
            m = _SPEAKER_RE.match(ln)
            if m and m.group(1).strip().lower() in name_to_idx:
                idx = name_to_idx[m.group(1).strip().lower()]
                turns.append((idx, f"{m.group(1).strip()}: {m.group(2).strip()}", tick))
                tick += 1
            elif not turns:
                trunk_lines.append(ln)
            else:
                # Continuation of previous turn
                prev_idx, prev_txt, prev_tk = turns[-1]
                turns[-1] = (prev_idx, prev_txt + " " + ln, prev_tk)
        if turns:
            episodes.append({"trunk": " ".join(trunk_lines), "turns": turns})
    return episodes


# ── Batch helpers ─────────────────────────────────────────────────────────────


def _pack_strand_batch(rows: list[tuple[list[int], list[int]]], dev: torch.device
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    L = max(2, max((len(i) for i, _ in rows), default=2))
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    ticks = torch.full((len(rows), L), PAD_TICK, dtype=torch.long)
    valid = torch.zeros(len(rows), L, dtype=torch.bool)
    for r, (i_, t_) in enumerate(rows):
        if i_:
            ids[r, :len(i_)] = torch.tensor(i_, dtype=torch.long)
            ticks[r, :len(t_)] = torch.tensor(t_, dtype=torch.long)
            valid[r, :len(i_)] = True
    return ids.to(dev), ticks.to(dev), valid.to(dev)


def _lm_loss(hidden: torch.Tensor, ids: torch.Tensor, loss_mask: torch.Tensor,
             lm_head_weight: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy over positions where ``loss_mask[:, 1:]`` is True."""
    shift_h = hidden[:, :-1, :]
    shift_y = ids[:, 1:]
    shift_m = loss_mask[:, 1:]
    if not bool(shift_m.any()):
        return hidden.sum() * 0.0
    sel_h = shift_h[shift_m]
    sel_y = shift_y[shift_m]
    logits = F.linear(sel_h.float(), lm_head_weight.float())
    return F.cross_entropy(logits, sel_y)


# ── Main grow & train entry point ─────────────────────────────────────────────


@dataclass
class NewSelfSpec:
    name: str
    paths: list[str] = field(default_factory=list)
    text: str = ""


@dataclass
class GrowConfig:
    base_ref: str = f"hf:{DEFAULT_REPO}"
    output_name: str = "custom-grow"
    mode: str = "domain"               # "domain" | "character"
    memory_policy: str = "shared"      # "shared" | "private"
    new_selves: list[NewSelfSpec] = field(default_factory=list)
    scene_script: str = ""             # optional multi-character script for Stage 2
    stage1_steps: int = 80
    stage2_steps: int = 60
    lr: float = 3e-4
    stage2_lr: float = 1.5e-4
    seq_len: int = 256
    seed: int = 42
    row_init: str = "mean"             # "mean" | "zero"
    device: str = "cuda:0"


def resolve_base_ref(base_spec: str) -> tuple[str, list[str]]:
    """Resolve revision name, local checkpoint name, or hf: ref -> (ckpt_ref, existing_self_names)."""
    spec = base_spec.strip()
    local_dir = CHECKPOINTS_DIR / spec
    if local_dir.is_dir() and (local_dir / "model.safetensors").exists():
        meta_p = local_dir / "braid_meta.json"
        names = json.loads(meta_p.read_text()).get("self_names", []) if meta_p.exists() else []
        return str(local_dir), names
    if Path(spec).is_dir() and (Path(spec) / "model.safetensors").exists():
        meta_p = Path(spec) / "braid_meta.json"
        names = json.loads(meta_p.read_text()).get("self_names", []) if meta_p.exists() else []
        return spec, names
    if spec.startswith("hf:"):
        return spec, []
    if spec in ("main", "shared", "private", "trunk", "ctrl"):
        ref = f"hf:{DEFAULT_REPO}" if spec == "main" else f"hf:{DEFAULT_REPO}@{spec}"
        default_names = ["S0", "S1", "S2", "S3", "S4 (Tweets)"] if spec == "main" else ["S0", "S1", "S2", "S3"]
        return ref, default_names
    return spec, []


def run_grow(cfg: GrowConfig, *,
             progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
             cancel_check: Optional[Callable[[], bool]] = None) -> dict[str, Any]:
    """Execute grow_strands + Stage 1 (private *_grow) + Stage 2 (links + merge) and save checkpoint."""
    _enable_sdpa_links()
    t0 = time.perf_counter()
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    def emit(stage: str, step: int, total: int, loss: Optional[float] = None, msg: str = "") -> None:
        if progress_cb is not None:
            vram = round(torch.cuda.memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
            progress_cb({
                "stage": stage,
                "step": step,
                "total": total,
                "loss": round(float(loss), 4) if loss is not None else None,
                "vram_mb": vram,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "message": msg,
            })

    if not cfg.new_selves:
        raise ValueError("At least one new self specification is required.")

    n_new = len(cfg.new_selves)
    tok = AutoTokenizer.from_pretrained(presets.TOKENIZER_NAME)

    # 1. Load and tokenize each newcomer's corpus
    emit("loading", 0, 1, msg=f"Reading & tokenizing {n_new} new self corpora…")
    new_chunks: list[list[list[int]]] = []
    new_docs_raw: list[list[str]] = []
    token_counts: dict[str, int] = {}
    for spec in cfg.new_selves:
        def _file_prog(idx: int, tot: int, fname: str, sname: str = spec.name) -> None:
            emit("loading", idx, max(1, tot), msg=f"[{sname}] Reading {idx}/{tot}: {fname}")

        docs = load_corpus_texts(spec.paths, spec.text, progress_cb=_file_prog, cancel_check=cancel_check)
        if cancel_check and cancel_check():
            return {"ok": False, "cancelled": True}
        if not docs:
            raise ValueError(f"New self {spec.name!r} has no text or readable files.")
        emit("loading", 1, 1, msg=f"[{spec.name}] Tokenizing {len(docs)} documents…")
        chunks = chunk_token_ids(docs, tok, seq_len=cfg.seq_len)
        if not chunks:
            raise ValueError(f"New self {spec.name!r} produced zero token chunks.")
        new_docs_raw.append(docs)
        new_chunks.append(chunks)
        token_counts[spec.name] = sum(len(c) for c in chunks)
        emit("loading", 1, 1, msg=f"[{spec.name}] Ready: {len(docs)} docs · {token_counts[spec.name]:,} tokens · {len(chunks):,} chunks")

    replay_chunks = chunk_token_ids(list(GENERAL_REPLAY_TEXTS), tok, seq_len=min(cfg.seq_len, 192))

    # 2. Load base checkpoint & call Kotodama's exact strands.grow_strands
    base_ref, existing_names = resolve_base_ref(cfg.base_ref)
    emit("loading", 0, 1, msg=f"Loading base checkpoint {base_ref} and growing +{n_new} self(s)…")
    ck = ckpt.load(base_ref)
    cfg0 = dict(ck["config"])
    k0 = int(cfg0["strand_k"])
    if not existing_names or len(existing_names) != k0:
        existing_names = [f"S{i}" for i in range(k0)]
    all_names = list(existing_names) + [s.name.strip() or f"S{k0 + i}" for i, s in enumerate(cfg.new_selves)]

    cfg1, sd1 = st.grow_strands(cfg0, ck["model"], new_partners=[], n_new=n_new, row_init=cfg.row_init)
    k1 = int(cfg1["strand_k"])

    # Normalize kernel config for RTX 4090 / 2070S
    valid_names = {f.name for f in fields(KotodamaModelConfig)}
    model_cfg_d = {k: v for k, v in cfg1.items() if k in valid_names}
    if model_cfg_d.get("attn_impl") in ("fa4", "fa2"):
        model_cfg_d["attn_impl"] = "sdpa"
    model_cfg_d["liger_rmsnorm_tuned"] = False
    model = KotodamaModel(KotodamaModelConfig(**model_cfg_d), init_weights=False)
    model.load_state_dict(sd1, strict=True)
    base_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = model.to(dev, base_dtype)

    # Snapshot pre-growth merge weights on general replay chunks (for gentle teacher retention in Stage 2)
    replay_teacher_w: list[torch.Tensor] = []
    if cfg.stage2_steps > 0 and hasattr(model, "strand_merge"):
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            model.strand_merge.present = list(range(k0))
            for rc in replay_chunks:
                rows = [(rc, [0] * len(rc))] * k1
                ids_r, ticks_r, valid_r = _pack_strand_batch(rows, dev)
                o_r = model(ids_r, strand_ticks=ticks_r, strand_valid=valid_r, strand_merge_mid=True, return_hidden=True)
                replay_teacher_w.append(o_r["merge_w"][0].detach().float().cpu())  # (S, k1) with 0 on grown cols
            model.strand_merge.present = None

    # ── STAGE 1: PRIVATE IDENTITY (*_grow ONLY, strand_cut=True) ──────────────
    s1_losses: list[float] = []
    if cfg.stage1_steps > 0:
        for name, p in model.named_parameters():
            is_grow = name.endswith("_grow")
            p.requires_grad_(is_grow)
            if is_grow:
                p.data = p.data.float()  # FP32 master precision for crisp AdamW updates

        grow_params = [p for p in model.parameters() if p.requires_grad]
        n_s1_params = sum(p.numel() for p in grow_params)
        opt1 = torch.optim.AdamW(grow_params, lr=cfg.lr, weight_decay=0.01)
        model.train()
        model.strand_cut = True
        model.strand_delta_off = False
        emit("stage1", 0, cfg.stage1_steps,
             msg=f"Stage 1: training {n_s1_params/1e6:.1f}M private *_grow params (old selves & trunk frozen)…")

        warmup = max(1, cfg.stage1_steps // 10)
        for step in range(1, cfg.stage1_steps + 1):
            if cancel_check and cancel_check():
                return {"ok": False, "cancelled": True}

            # Cosine LR with linear warmup
            if step <= warmup:
                lr_now = cfg.lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, cfg.stage1_steps - warmup)
                lr_now = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt1.param_groups:
                pg["lr"] = lr_now

            # Build 1 episode of K1 rows: existing rows blank (valid=False), newcomers get their chunks
            rows: list[tuple[list[int], list[int]]] = [([], []) for _ in range(k0)]
            for j in range(n_new):
                ch = rng.choice(new_chunks[j])
                rows.append((ch, [0] * len(ch)))

            ids_b, ticks_b, valid_b = _pack_strand_batch(rows, dev)
            loss_mask = valid_b.clone()
            loss_mask[:k0] = False  # loss ONLY on the newly grown selves

            opt1.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(ids_b, strand_ticks=ticks_b, strand_valid=valid_b, return_hidden=True)
                loss = _lm_loss(out["hidden"], ids_b, loss_mask, model.get_lm_head_weight())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(grow_params, 1.0)
            opt1.step()

            lv = float(loss.item())
            s1_losses.append(lv)
            if step == 1 or step % 5 == 0 or step == cfg.stage1_steps:
                emit("stage1", step, cfg.stage1_steps, loss=lv,
                     msg=f"Stage 1 step {step}/{cfg.stage1_steps} · loss={lv:.3f} · lr={lr_now:.1e}")

    # ── STAGE 2: JOIN THE ROOM (LINKS + MERGE; OLD SELVES REMAIN FROZEN!) ────
    s2_losses: list[float] = []
    parsed_scenes = parse_character_scenes(cfg.scene_script, all_names) if cfg.scene_script.strip() else []

    if cfg.stage2_steps > 0:
        grow_pg: list[torch.nn.Parameter] = []
        link_merge_pg: list[torch.nn.Parameter] = []
        for name, p in model.named_parameters():
            if name.endswith("_grow"):
                p.requires_grad_(True)
                p.data = p.data.float()
                grow_pg.append(p)
            elif name.startswith("strand_links.") or name.startswith("strand_merge."):
                p.requires_grad_(True)
                p.data = p.data.float()
                link_merge_pg.append(p)
            else:
                p.requires_grad_(False)

        all_s2_params = grow_pg + link_merge_pg
        opt2 = torch.optim.AdamW([
            {"params": grow_pg, "lr": cfg.stage2_lr * 0.25, "weight_decay": 0.01},
            {"params": link_merge_pg, "lr": cfg.stage2_lr, "weight_decay": 0.01},
        ])
        model.train()
        model.strand_cut = False
        model.strand_delta_off = False
        emit("stage2", 0, cfg.stage2_steps,
             msg=f"Stage 2 ({cfg.memory_policy}): training links + merge ({sum(p.numel() for p in all_s2_params)/1e6:.1f}M params)…")

        warmup2 = max(1, cfg.stage2_steps // 10)
        for step in range(1, cfg.stage2_steps + 1):
            if cancel_check and cancel_check():
                return {"ok": False, "cancelled": True}

            if step <= warmup2:
                scale = step / warmup2
            else:
                prog = (step - warmup2) / max(1, cfg.stage2_steps - warmup2)
                scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt2.param_groups[0]["lr"] = cfg.stage2_lr * 0.25 * scale
            opt2.param_groups[1]["lr"] = cfg.stage2_lr * scale

            opt2.zero_grad(set_to_none=True)
            roll = step % 5

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                if parsed_scenes and roll in (0, 2):
                    # Multi-character tick-clock scene episode!
                    ep = rng.choice(parsed_scenes)
                    trunk_ids = tok.encode(ep["trunk"], add_special_tokens=False) if ep["trunk"] else []
                    rows_s: list[tuple[list[int], list[int]]] = [
                        (list(trunk_ids), [-1] * len(trunk_ids)) for _ in range(k1)
                    ]
                    active_rows: set[int] = set()
                    for s_idx, turn_txt, tk in ep["turns"]:
                        if 0 <= s_idx < k1:
                            t_ids = tok.encode(" " + turn_txt, add_special_tokens=False)
                            if len(rows_s[s_idx][0]) + len(t_ids) <= cfg.seq_len:
                                rows_s[s_idx][0].extend(t_ids)
                                rows_s[s_idx][1].extend([tk] * len(t_ids))
                                active_rows.add(s_idx)
                    ids_b, ticks_b, valid_b = _pack_strand_batch(rows_s, dev)
                    lmask = valid_b.clone()
                    for r_i in range(k1):
                        if r_i not in active_rows:
                            lmask[r_i] = False
                        elif trunk_ids:
                            lmask[r_i, :len(trunk_ids)] = False
                    out = model(ids_b, strand_ticks=ticks_b, strand_valid=valid_b, return_hidden=True)
                    loss = _lm_loss(out["hidden"], ids_b, lmask, model.get_lm_head_weight())

                elif roll in (0, 1, 2):
                    # Cross-self memory/lookup episode (shared) OR isolated parallel pass (private)
                    j = rng.randrange(n_new)
                    ch = rng.choice(new_chunks[j])
                    mid = max(12, min(len(ch) - 10, len(ch) // 2))
                    ctx_part, cont_part = ch[:mid], ch[mid:]
                    new_row = k0 + j
                    partner = rng.randrange(k0)
                    rows_s = [([], []) for _ in range(k1)]
                    if cfg.memory_policy == "shared":
                        # Plant context in newcomer at tick 0; partner predicts continuation at tick 1
                        rows_s[new_row] = (ctx_part, [0] * len(ctx_part))
                        # Also give partner a brief overlap cue + continuation to predict from link memory
                        cue = ctx_part[-min(8, len(ctx_part)):]
                        p_seq = cue + cont_part
                        rows_s[partner] = (p_seq, [1] * len(p_seq))
                        # Fill another newcomer if present so links learn to discriminate sources
                        if n_new > 1:
                            other_j = (j + 1) % n_new
                            och = rng.choice(new_chunks[other_j])[:mid]
                            rows_s[k0 + other_j] = (och, [0] * len(och))
                        ids_b, ticks_b, valid_b = _pack_strand_batch(rows_s, dev)
                        lmask = torch.zeros_like(valid_b)
                        lmask[partner, len(cue):len(p_seq)] = True
                    else:
                        # Private policy: each newcomer trains on its own text while links stay live
                        for jj in range(n_new):
                            cjj = rng.choice(new_chunks[jj])
                            rows_s[k0 + jj] = (cjj, [0] * len(cjj))
                        # Give one existing self a general replay chunk
                        rc = rng.choice(replay_chunks)
                        rows_s[partner] = (rc, [0] * len(rc))
                        ids_b, ticks_b, valid_b = _pack_strand_batch(rows_s, dev)
                        lmask = valid_b.clone()
                        lmask[:k0] = False
                    out = model(ids_b, strand_ticks=ticks_b, strand_valid=valid_b, return_hidden=True)
                    loss = _lm_loss(out["hidden"], ids_b, lmask, model.get_lm_head_weight())

                elif roll == 3:
                    # Fronted routing episode on newcomer's domain (strand_merge_mid=True)
                    j = rng.randrange(n_new)
                    ch = rng.choice(new_chunks[j])
                    rows_s = [(ch, [0] * len(ch))] * k1
                    ids_b, ticks_b, valid_b = _pack_strand_batch(rows_s, dev)
                    out = model(ids_b, strand_ticks=ticks_b, strand_valid=valid_b,
                                strand_merge_mid=True, return_hidden=True)
                    lm_l = _lm_loss(out["hidden"], ids_b[:1], valid_b[:1], model.get_lm_head_weight())
                    # Gentle routing supervision so AUTO learns to front newcomer k0+j on its own domain
                    mw = out["merge_w"][0].float().clamp_min(1e-6)  # (S, k1)
                    route_l = -torch.log(mw[:, k0 + j]).mean()
                    loss = lm_l + 0.20 * route_l

                else:
                    # Fronted replay episode on general English (keep S0..S_{k0-1} routing intact!)
                    r_idx = rng.randrange(len(replay_chunks))
                    rc = replay_chunks[r_idx]
                    rows_s = [(rc, [0] * len(rc))] * k1
                    ids_b, ticks_b, valid_b = _pack_strand_batch(rows_s, dev)
                    out = model(ids_b, strand_ticks=ticks_b, strand_valid=valid_b,
                                strand_merge_mid=True, return_hidden=True)
                    lm_l = _lm_loss(out["hidden"], ids_b[:1], valid_b[:1], model.get_lm_head_weight())
                    if r_idx < len(replay_teacher_w):
                        tw = replay_teacher_w[r_idx].to(dev)
                        mw = out["merge_w"][0].float().clamp_min(1e-6)
                        kl_l = -(tw * torch.log(mw)).sum(dim=-1).mean()
                        loss = lm_l + 0.25 * kl_l
                    else:
                        loss = lm_l

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_s2_params, 1.0)
            opt2.step()

            lv = float(loss.item())
            s2_losses.append(lv)
            if step == 1 or step % 5 == 0 or step == cfg.stage2_steps:
                emit("stage2", step, cfg.stage2_steps, loss=lv,
                     msg=f"Stage 2 step {step}/{cfg.stage2_steps} · loss={lv:.3f}")

    # 3. Save native Kotodama HF-layout checkpoint (BF16)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", cfg.output_name.strip()).strip("-") or "custom-grow"
    out_dir = CHECKPOINTS_DIR / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    emit("saving", 0, 1, msg=f"Saving grown checkpoint ({k1} selves) to {out_dir}…")

    model.eval()
    save_sd: dict[str, torch.Tensor] = {}
    for k_t, v_t in model.state_dict().items():
        t_cpu = v_t.detach().cpu()
        if t_cpu.is_floating_point():
            t_cpu = t_cpu.to(torch.bfloat16)
        save_sd[k_t] = t_cpu.contiguous()

    save_file(save_sd, str(out_dir / "model.safetensors"))
    (out_dir / "aliases.json").write_text("{}\n", encoding="utf-8")

    # Preserve full checkpoint config with updated strand_k & strand_k_grown
    out_cfg = dict(cfg1)
    out_cfg["attn_impl"] = "sdpa"
    out_cfg["liger_rmsnorm_tuned"] = False
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "name": safe_name,
        "base": cfg.base_ref,
        "mode": cfg.mode,
        "memory_policy": cfg.memory_policy,
        "strand_k": k1,
        "strand_k_grown": n_new,
        "self_names": all_names,
        "token_counts": token_counts,
        "stage1_steps": cfg.stage1_steps,
        "stage2_steps": cfg.stage2_steps,
        "stage1_loss_start": round(s1_losses[0], 4) if s1_losses else None,
        "stage1_loss_end": round(s1_losses[-1], 4) if s1_losses else None,
        "stage2_loss_start": round(s2_losses[0], 4) if s2_losses else None,
        "stage2_loss_end": round(s2_losses[-1], 4) if s2_losses else None,
        "elapsed_s": elapsed,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "braid_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    del model, save_sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emit("done", 1, 1, loss=s2_losses[-1] if s2_losses else (s1_losses[-1] if s1_losses else None),
         msg=f"Grew {safe_name} ({k1} selves) in {elapsed:.1f}s")
    return {"ok": True, "output_name": safe_name, "path": str(out_dir), "meta": meta}


def main() -> None:
    p = argparse.ArgumentParser(description="Braid Grow — Grow & train new selves onto a Kotodama Strands model")
    p.add_argument("--base", default="main", help="main | shared | private | trunk | local checkpoint name")
    p.add_argument("--out", required=True, help="Output checkpoint name under checkpoints/")
    p.add_argument("--self", action="append", default=[], dest="selves",
                   help="Spec 'Name=path1,path2' (repeat for multiple new selves)")
    p.add_argument("--mode", default="domain", choices=["domain", "character"])
    p.add_argument("--memory-policy", default="shared", choices=["shared", "private"])
    p.add_argument("--scenes", default="", help="Optional path to multi-character scene script (.txt/.md)")
    p.add_argument("--stage1-steps", type=int, default=80)
    p.add_argument("--stage2-steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    specs: list[NewSelfSpec] = []
    for raw in args.selves:
        name, _, plist = raw.partition("=")
        if not name or not plist:
            raise SystemExit(f"Invalid --self {raw!r}; expected Name=path[,path2]")
        specs.append(NewSelfSpec(name=name.strip(), paths=[x.strip() for x in plist.split(",") if x.strip()]))

    scene_txt = Path(args.scenes).expanduser().read_text(encoding="utf-8") if args.scenes else ""
    cfg = GrowConfig(
        base_ref=args.base,
        output_name=args.out,
        mode=args.mode,
        memory_policy=args.memory_policy,
        new_selves=specs,
        scene_script=scene_txt,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        lr=args.lr,
        seq_len=args.seq_len,
        device=args.device,
    )
    res = run_grow(cfg, progress_cb=lambda d: print(f"[braid-grow] {d['message']}", flush=True))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
