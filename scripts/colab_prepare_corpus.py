#!/usr/bin/env python3
"""
Fast Gigabit HuggingFace Streaming 7-Liberal-Arts Corpus Builder for Braid Toroid-500M on Colab H100.

Streams directly from HuggingFace -> SmolLM2-135M BPE (V=49152) -> exact 7-Art LUT classification ->
Braid uint16 `.btok` shards straight onto Google Drive (resumable, zero home-upload bottleneck!).
Also symlinks the uploaded 48 Canonical Trivium/Quadrivium books (`canon_art*_0000.btok`) and
writes our empirically proven winning schedule (`spiral_500m.json`: ABABCBCDCDEDEFG Spiral +
Toroidal Depth Curriculum 2->3->4->6 + 15% balanced consolidation tail!).
"""
import argparse, glob, json, math, os, random, struct, subprocess, time
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

BTOK_MAGIC = 0x4B4F5442
BTOK_VERSION = 1
BTOK_DTYPE_U16 = 2
VOCAB_SIZE = 49152
EOS_ID = 0

ART_NAMES = [
    "art0_grammar",
    "art1_logic",
    "art2_rhetoric",
    "art3_arithmetic",
    "art4_geometry",
    "art5_harmonics",
    "art6_cosmology",
]

DOMAIN_KEYWORDS = {
    1: ["logic","logical","premise","deduc","induc","syllog","proof","prove","contradict","fallacy","valid","therefore","implies","theorem","axiom","boolean","algorithm","function","syntax","compile","python","debug","argument","hypothesis","dialectic","conclusion","reason","infer","question","answer","step","verify","true","false","define","definition"],
    2: ["rhetoric","orator","speech","essay","novel","author","literary","literature","history","historical","century","empire","king","queen","parliament","treaty","society","culture","ethics","moral","political","politics","citizen","justice","narrative","metaphor","tragedy","comedy","character","chapter","biography","persuad","eloquen","philosoph","civilization","revolution","ancient"],
    3: ["arithmetic","algebra","number","integer","prime","fraction","decimal","ratio","equation","polynomial","factor","multiply","divide","subtract","sum","product","percent","probability","combinator","modulo","exponent","logarithm","series","sequence","digit","calculate","computation","formula","variable","solve"],
    4: ["geometry","geometric","triangle","circle","angle","polygon","sphere","cube","radius","diameter","perimeter","area","volume","perpendicular","parallel","coordinate","vector","matrix","tensor","manifold","topology","curvature","dimension","surface","euclidean","projection","symmetry","rotation","calculus","derivative","integral","force","velocity","acceleration","mechanics"],
    5: ["music","musical","melody","harmony","harmonic","chord","octave","rhythm","tempo","symphony","sonata","counterpoint","acoustic","sound","pitch","tone","frequency","wavelength","wave","oscillat","resonan","vibrat","fourier","spectrum","signal","amplitude","phase","poem","poetry","verse","stanza","meter","rhyme","lyric","song","sing","choir","orchestra","piano","violin"],
    6: ["astronomy","astronom","cosmos","cosmic","cosmolog","universe","galaxy","galax","planet","solar","star","stellar","orbit","gravity","gravitation","relativity","spacetime","quantum","photon","nebula","telescope","eclipse","supernova","thermodynam","entropy","equilibrium","attractor","dynamical","evolution","ecosystem","biosphere","climate","geology","tectonic","atmosphere","astrophys"],
}

def build_art_luts(tok_json_path: str):
    vocab = json.load(open(tok_json_path, "r", encoding="utf-8"))["model"]["vocab"]
    luts = np.zeros((7, VOCAB_SIZE), dtype=np.float32)
    rarity = np.zeros(VOCAB_SIZE, dtype=np.float32)
    sym = np.zeros(VOCAB_SIZE, dtype=np.float32)
    math_chars = set("0123456789=+-*/^\\{}[]<>%$|∑∫√πθ")
    pure_math_ops = set("=+*/^∑∫√πθ≠≤≥≈")
    log_max = math.log(float(VOCAB_SIZE))
    for tok, idx in vocab.items():
        if idx <= 0 or idx >= VOCAB_SIZE or (tok.startswith("<") and tok.endswith(">")):
            continue
        clean = tok.lstrip("ĠĊ").lower()
        if not clean: continue
        rarity[idx] = math.log1p(max(0, idx - 256)) / log_max if idx >= 256 else 0.15
        if any(c in math_chars for c in clean):
            sym[idx] = 1.0
        if any(c in pure_math_ops for c in clean) and len(clean) <= 3:
            luts[3, idx] = max(luts[3, idx], 0.6)
        if len(clean) >= 3 and clean.isalpha():
            for art_id, kws in DOMAIN_KEYWORDS.items():
                for kw in kws:
                    if clean == kw or (len(kw) >= 5 and clean.startswith(kw)):
                        luts[art_id, idx] = max(luts[art_id, idx], 1.5 if clean == kw else 1.0)
                        break
    return luts, rarity, sym

class ArtWriter:
    def __init__(self, out_dir, art_name, shard_tokens=100_000_000):
        self.out_dir = out_dir
        self.art_name = art_name
        self.shard_tokens = shard_tokens
        existing = sorted(glob.glob(os.path.join(out_dir, f"{art_name}_*.btok")))
        self.shard_idx = len(existing)
        self.buf = []
        self.buf_len = 0
        self.total_written = 0

    def add(self, ids_u16: np.ndarray):
        self.buf.append(ids_u16)
        self.buf_len += len(ids_u16)
        if self.buf_len >= self.shard_tokens:
            self.flush()

    def flush(self):
        if self.buf_len == 0: return
        arr = np.concatenate(self.buf).astype(np.uint16, copy=False)
        path = os.path.join(self.out_dir, f"{self.art_name}_{self.shard_idx:04d}.btok")
        hdr = struct.pack("<IIIIQ40s", BTOK_MAGIC, BTOK_VERSION, VOCAB_SIZE, BTOK_DTYPE_U16, len(arr), b"\x00" * 40)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(hdr)
            arr.tofile(f)
        os.replace(tmp, path)
        self.total_written += len(arr)
        self.shard_idx += 1
        self.buf.clear()
        self.buf_len = 0
        print(f"  [SHARD] {os.path.basename(path)} ({len(arr)/1e6:.2f}M tok)", flush=True)

def write_500m_spiral_schedule(out_dir: str):
    """
    Winning Recipe from our 12-Run Balanced 6x2 Zero-Confound Campaign:
      - Stage-level ABABCBCDCDEDEFG Spiral over [0.00 .. 0.85] (our #1 unseen math & Pareto winner!)
      - Toroidal Depth Curriculum (max_passes: 2 -> 3 -> 4 -> 6) (-2.0 PPL & -8.5% wall time!)
      - Upgraded 15% Balanced High-Synthesis Consolidation Tail [0.85 .. 1.00] during cosine LR cooldown
      - Canonical 48 Trivium/Quadrivium Gutenberg classics upsampled 6.0x!
    """
    sched = {
        "name": "Toroid-500M Spiral Trivium->Quadrivium (ABABCBCDCDEDEFG + DepthCurr 2->3->4->6 + 15% Consolidation Tail)",
        "tracks": ART_NAMES,
        "canon_upsample": 6.0,
        "knots": [
            {"p": 0.00, "max_passes": 2, "w": [0.68, 0.14, 0.08, 0.04, 0.03, 0.02, 0.01]}, # A: Grammar & Etymology
            {"p": 0.07, "max_passes": 2, "w": [0.30, 0.44, 0.12, 0.06, 0.04, 0.02, 0.02]}, # B: Logic
            {"p": 0.13, "max_passes": 2, "w": [0.54, 0.24, 0.10, 0.05, 0.03, 0.02, 0.02]}, # A': Revisit Grammar via Logic
            {"p": 0.20, "max_passes": 3, "w": [0.22, 0.42, 0.18, 0.08, 0.05, 0.03, 0.02]}, # B': Deepen Logic
            {"p": 0.28, "max_passes": 3, "w": [0.12, 0.20, 0.42, 0.11, 0.08, 0.04, 0.03]}, # C: Rhetoric
            {"p": 0.34, "max_passes": 4, "w": [0.12, 0.36, 0.24, 0.12, 0.08, 0.04, 0.04]}, # B'': Revisit Logic via Rhetoric
            {"p": 0.42, "max_passes": 4, "w": [0.08, 0.16, 0.38, 0.18, 0.11, 0.05, 0.04]}, # C': Deepen Rhetoric
            {"p": 0.50, "max_passes": 4, "w": [0.07, 0.14, 0.18, 0.36, 0.14, 0.06, 0.05]}, # D: Arithmetic
            {"p": 0.57, "max_passes": 6, "w": [0.07, 0.14, 0.26, 0.22, 0.18, 0.07, 0.06]}, # C''/E: Rhetoric + Geometry bridge
            {"p": 0.65, "max_passes": 6, "w": [0.06, 0.12, 0.16, 0.20, 0.30, 0.09, 0.07]}, # E: Geometry & Physics
            {"p": 0.72, "max_passes": 6, "w": [0.06, 0.12, 0.16, 0.26, 0.20, 0.12, 0.08]}, # D': Revisit Arithmetic via Geometry
            {"p": 0.79, "max_passes": 6, "w": [0.06, 0.12, 0.18, 0.18, 0.20, 0.16, 0.10]}, # F: Harmonics
            {"p": 0.85, "max_passes": 6, "w": [0.07, 0.14, 0.20, 0.18, 0.18, 0.10, 0.13]}, # G: Cosmology & Grand Synthesis
            # 15% Balanced High-Synthesis Consolidation Tail across cosine LR cooldown!
            {"p": 0.88, "max_passes": 6, "w": [0.10, 0.15, 0.24, 0.18, 0.17, 0.08, 0.08]},
            {"p": 1.00, "max_passes": 6, "w": [0.10, 0.15, 0.24, 0.18, 0.17, 0.08, 0.08]},
        ],
    }
    path = os.path.join(out_dir, "spiral_500m.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sched, f, indent=2)
    print(f"Wrote winning 500M Spiral+Depth+15%Tail schedule -> {path}", flush=True)

def stream_source(ds_iter, text_fn, tok, luts, rarity, sym, writers, target_tokens, forced_art=None, src="fineweb", label="", batch_size=256):
    t0 = time.time()
    collected = 0
    batch_texts = []
    art_toks = np.zeros(7, dtype=np.int64)
    next_log = 25_000_000

    def process_batch(texts):
        nonlocal collected
        enc = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
        for ids in enc:
            if len(ids) < 24: continue
            arr = np.empty(len(ids) + 1, dtype=np.uint16)
            arr[:-1] = ids
            arr[-1] = EOS_ID
            if forced_art is not None:
                art = forced_art
            else:
                doc = arr[:-1]
                scores = luts[:, doc].mean(axis=1)
                doc_rar = float(rarity[doc].mean())
                doc_sym = float(sym[doc].mean())
                # Exact calibrated 7-Art classifier from build_liberal_arts.py!
                scores[0] = max(0.0, min(0.5, 0.56 - doc_rar)) * 0.14 - doc_sym * 0.12
                if src == "finemath":
                    scores[3] += 0.012
                    scores[4] += 0.018
                    scores[0] = -1.0; scores[1] -= 0.01; scores[2] = -1.0; scores[5] = -1.0
                elif src == "cosmopedia":
                    scores[0] += 0.004
                    scores[4] += 0.005
                else:  # fineweb
                    scores[4] += 0.005
                    scores[5] += 0.003
                    scores[6] += 0.004
                art = int(np.argmax(scores))
            writers[art].add(arr)
            art_toks[art] += len(arr)
            collected += len(arr)

    for row in ds_iter:
        txt = text_fn(row)
        if not txt or len(txt) < 60: continue
        batch_texts.append(txt)
        if len(batch_texts) >= batch_size:
            process_batch(batch_texts)
            batch_texts.clear()
            if collected >= target_tokens:
                break
            if collected >= next_log:
                dt = max(1.0, time.time() - t0)
                dist = "/".join(f"{int(round(100.0 * c / max(1, collected)))}" for c in art_toks)
                print(f"  [{label}] {collected/1e6:6.1f}M / {target_tokens/1e6:.0f}M tok ({collected/dt/1e6:.2f}M tok/s) [7-Art %: {dist}]", flush=True)
                while next_log <= collected:
                    next_log += 25_000_000
    if batch_texts and collected < target_tokens:
        process_batch(batch_texts)
    dt = max(1.0, time.time() - t0)
    dist = "/".join(f"{int(round(100.0 * c / max(1, collected)))}" for c in art_toks)
    print(f"  [DONE {label}] {collected/1e6:.2f}M tok in {dt:.0f}s ({collected/dt/1e6:.2f}M tok/s) [7-Art %: {dist}]", flush=True)
    return collected

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="Output liberal_arts directory (e.g. /content/drive/MyDrive/Braid500M/liberal_arts)")
    ap.add_argument("--canon-dir", default="", help="Optional dir with uploaded canon_art*_0000.btok")
    ap.add_argument("--val-dir", default="", help="Optional dir with uploaded val_*.btok")
    ap.add_argument("--braid-bin", default="", help="Path to braid_cli to synthesize reasoning shard")
    ap.add_argument("--scale", type=float, default=1.0, help="1.0 = ~2.5B tok fast Wave-1 (~15 min); 2.5 = ~6.2B tok full pool")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    write_500m_spiral_schedule(args.out_dir)

    # Link canonical Trivium/Quadrivium books + val.btok
    if args.canon_dir and os.path.isdir(args.canon_dir):
        for cf in sorted(glob.glob(os.path.join(args.canon_dir, "canon_art*_*.btok"))):
            dst = os.path.join(args.out_dir, os.path.basename(cf))
            if not os.path.exists(dst): os.symlink(cf, dst)
        print(f"Linked {len(glob.glob(os.path.join(args.out_dir, 'canon_art*_*.btok')))} canonical Trivium/Quadrivium shards.", flush=True)
    if args.val_dir and os.path.exists(os.path.join(args.val_dir, "val_general.btok")):
        vdst = os.path.join(args.out_dir, "val.btok")
        if not os.path.exists(vdst): os.symlink(os.path.join(args.val_dir, "val_general.btok"), vdst)

    # Skip if already populated at target scale
    existing_bytes = sum(os.path.getsize(p) for p in glob.glob(os.path.join(args.out_dir, "art*_*.btok")))
    existing_toks = existing_bytes / 2.0
    target_total = int(2_500_000_000 * args.scale)
    if existing_toks >= target_total * 0.9:
        print(f"[SKIP] Already have {existing_toks/1e9:.2f}B tokens in {args.out_dir} (target {target_total/1e9:.2f}B).", flush=True)
        return

    print("Loading SmolLM2-135M fast BPE tokenizer & 7-Art LUTs...", flush=True)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    tok_json = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots/*/tokenizer.json"))[0]
    luts, rarity, sym = build_art_luts(tok_json)
    writers = [ArtWriter(args.out_dir, nm, shard_tokens=100_000_000) for nm in ART_NAMES]

    # 1. TinyStories (Grammar Foundation -> art0_grammar)
    n_ts = int(220_000_000 * args.scale)
    ds_ts = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    stream_source(ds_ts, lambda r: r.get("text", ""), tok, luts, rarity, sym, writers, n_ts, forced_art=0, src="tinystories", label="TinyStories")

    # 2. FineWeb-Edu sample-10BT (skip first 4000 docs to guarantee zero overlap with any early val slice)
    n_fw = int(1_350_000_000 * args.scale)
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).skip(4000)
    stream_source(ds_fw, lambda r: r.get("text", ""), tok, luts, rarity, sym, writers, n_fw, forced_art=None, src="fineweb", label="FineWeb-Edu")

    # 3. Cosmopedia-v2 (Structured Textbooks / Stories -> routed across arts)
    n_co = int(430_000_000 * args.scale)
    ds_co = load_dataset("HuggingFaceTB/smollm-corpus", name="cosmopedia-v2", split="train", streaming=True)
    stream_source(ds_co, lambda r: r.get("text", ""), tok, luts, rarity, sym, writers, n_co, forced_art=None, src="cosmopedia", label="Cosmopedia-v2")

    # 4. FineMath-4plus (Math / Algebra / Geometry -> routed cleanly between art3 & art4!)
    n_fm = int(400_000_000 * args.scale)
    ds_fm = load_dataset("HuggingFaceTB/finemath", name="finemath-4plus", split="train", streaming=True)
    stream_source(ds_fm, lambda r: r.get("text", ""), tok, luts, rarity, sym, writers, n_fm, forced_art=None, src="finemath", label="FineMath-4plus")

    for w in writers: w.flush()

    # 5. Native Braid Synthetic Multi-Hop & Syllogism Reasoning Shard -> art1_logic!
    n_reas = int(100_000_000 * args.scale)
    existing_synth = glob.glob(os.path.join(args.out_dir, "art1_logic_synth_*.btok"))
    if not existing_synth and n_reas > 0:
        out_reas = os.path.join(args.out_dir, f"art1_logic_synth_{int(time.time())%10000}.btok")
        if args.braid_bin and os.path.exists(args.braid_bin):
            print(f"Generating {n_reas/1e6:.0f}M synthetic multi-hop/syllogism tokens via braid_cli...", flush=True)
            subprocess.run([args.braid_bin, "--gen-reasoning-shard", "--out-file", out_reas, "--tokens", str(n_reas), "--seed", "202605"], check=True)
        else:
            print(f"Generating {n_reas/1e6:.0f}M synthetic multi-hop/syllogism tokens in pure Python (TPU/CPU mode)...", flush=True)
            generate_reasoning_shard_py(out_reas, n_reas, tok, seed=202605)

    tot_bytes = sum(os.path.getsize(p) for p in glob.glob(os.path.join(args.out_dir, "*.btok")) if not os.path.basename(p).startswith("val"))
    print(f"\n=== COLAB 7-ART CORPUS READY: {tot_bytes/2/1e9:.2f}B tokens in {args.out_dir} ===", flush=True)


def generate_reasoning_shard_py(out_path: str, target_tokens: int, tok, seed: int = 202605):
    """Exact pure-Python equivalent of BraidEngine::generateReasoningShard for TPU VMs (no CUDA binary needed)."""
    NAMES = [
        "Ada", "Bram", "Cleo", "Dante", "Elin", "Farah", "Gideon", "Hana", "Idris", "Juno",
        "Kael", "Lina", "Milo", "Noor", "Orin", "Petra", "Quinn", "Rhea", "Soren", "Talia",
        "Umar", "Vesper", "Wren", "Yara", "Zane", "Asha", "Cyrus", "Freya", "Hugo", "Iris",
    ]
    ITEMS = [
        "key", "compass", "prism", "lantern", "scroll", "ring", "ledger", "crystal", "badge", "seal",
        "flute", "mirror", "clock", "coin", "tablet", "locket", "chalice", "blade", "quill", "globe",
    ]
    COLORS = [
        "amber", "cobalt", "crimson", "emerald", "ivory", "indigo", "ochre", "silver", "violet", "scarlet",
        "jade", "copper", "obsidian", "saffron", "azure", "bronze",
    ]
    PLACES = [
        "tower", "harbor", "vault", "library", "foundry", "chapel", "garden", "observatory", "bridge", "citadel",
        "market", "cavern", "gallery", "beacon", "courtyard", "archive",
    ]
    rng = random.Random(seed)
    chunks = []
    total_toks = 0
    episodes = 0
    t0 = time.time()
    BATCH = 2048

    while total_toks < target_tokens:
        texts = []
        for _ in range(BATCH):
            kind = rng.randrange(6)
            if kind == 0:
                hops = 2 + rng.randrange(3)
                nm = rng.sample(NAMES, hops + 2)
                col = rng.sample(COLORS, 2)
                facts = [f"{nm[h]} passes the parcel to {nm[h+1]}." for h in range(hops)]
                facts.append(f"{nm[hops]} places the parcel in the {col[0]} box.")
                facts.append(f"{nm[hops+1]} guards the {col[1]} box.")
                rng.shuffle(facts)
                txt = (f"Relay puzzle:\n{' '.join(facts)} "
                       f"\nQuestion: Starting from {nm[0]}, which box receives the parcel?\nAnswer: The {col[0]} box.")
            elif kind == 1:
                n = 3 + rng.randrange(3)
                nm = rng.sample(NAMES, n)
                facts = [f"{nm[i]} is taller than {nm[i+1]}." for i in range(n - 1)]
                rng.shuffle(facts)
                ask_tall = rng.randrange(2) == 0
                ans = nm[0] if ask_tall else nm[-1]
                txt = (f"Ordering puzzle:\n{' '.join(facts)} "
                       f"\nQuestion: Who is the {'tallest' if ask_tall else 'shortest'}?\nAnswer: {ans}.")
            elif kind == 2:
                a, b, c = 1 + rng.randrange(15), 1 + rng.randrange(15), 1 + rng.randrange(15)
                steps = 3 + rng.randrange(3)
                parts = [f"State trace:\nStart with a = {a}, b = {b}, c = {c}.\n"]
                for _ in range(steps):
                    op = rng.randrange(5)
                    delta = 1 + rng.randrange(9)
                    if op == 0: a += delta; parts.append(f"Add {delta} to a. ")
                    elif op == 1: b -= delta; parts.append(f"Subtract {delta} from b. ")
                    elif op == 2: a, b = b, a; parts.append("Swap a and b. ")
                    elif op == 3: c += a; parts.append("Add a to c. ")
                    else: b, c = c, b; parts.append("Swap b and c. ")
                qv = rng.randrange(3)
                qn, ans = (("a", a), ("b", b), ("c", c))[qv]
                parts.append(f"\nQuestion: What is the final value of {qn}?\nAnswer: {ans}.")
                txt = "".join(parts)
            elif kind == 3:
                x, y, z = 10 + rng.randrange(90), 2 + rng.randrange(30), 2 + rng.randrange(12)
                mode = rng.randrange(3)
                if mode == 0:
                    ans = (x + y) * z
                    txt = (f"Math problem:\nCompute ({x} + {y}) * {z}.\nStep 1: {x} + {y} = {x+y}."
                           f"\nStep 2: {x+y} * {z} = {ans}.\nAnswer: {ans}.")
                elif mode == 1:
                    ans = x * z - y
                    txt = f"Math problem:\nCompute {x} * {z} - {y}.\nAnswer: {ans}."
                else:
                    ans = (x + y + z) % 7
                    txt = (f"Modular arithmetic:\nFind ({x} + {y} + {z}) mod 7.\nSum is {x+y+z}, "
                           f"remainder modulo 7 is {ans}.\nAnswer: {ans}.")
            elif kind == 4:
                its = rng.sample(ITEMS, 6)
                st = [its[0], its[1]]
                parts = [f"List simulation:\nStart with [{st[0]}, {st[1]}]. "]
                nxt = 2
                for _ in range(3 + rng.randrange(3)):
                    if len(st) > 1 and rng.randrange(3) == 0:
                        st.pop(); parts.append("Remove the last item. ")
                    elif nxt < 6 and rng.randrange(2) == 0:
                        st.append(its[nxt]); nxt += 1; parts.append(f"Append {st[-1]}. ")
                    else:
                        st.reverse(); parts.append("Reverse the list. ")
                ask_first = rng.randrange(2) == 0
                txt = ("".join(parts) +
                       f"\nQuestion: What is the {'first' if ask_first else 'last'} item in the list?\n"
                       f"Answer: {st[0] if ask_first else st[-1]}.")
            else:
                nm = rng.sample(NAMES, 2)
                it = rng.sample(ITEMS, 2)
                pl = rng.sample(PLACES, 2)
                col = rng.sample(COLORS, 2)
                facts = [
                    f"{nm[0]} owns the {it[0]}.", f"{nm[1]} owns the {it[1]}.",
                    f"The {it[0]} is stored in the {pl[0]}.", f"The {it[1]} is stored in the {pl[1]}.",
                    f"The {pl[0]} has a {col[0]} roof.", f"The {pl[1]} has a {col[1]} roof.",
                ]
                rng.shuffle(facts)
                tgt = rng.randrange(2)
                txt = (f"Deduction:\n{' '.join(facts)} \nQuestion: What roof color covers the building "
                       f"storing {nm[tgt]}'s item?\nAnswer: {col[tgt]}.")
            texts.append(txt)

        enc = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
        flat = []
        for ids in enc:
            flat.extend(ids)
            flat.append(EOS_ID)
        arr = np.asarray(flat, dtype=np.uint16)
        chunks.append(arr)
        total_toks += len(arr)
        episodes += BATCH
        if total_toks % 20_000_000 < len(arr):
            dt = max(0.5, time.time() - t0)
            print(f"  [reasoning-py] {total_toks/1e6:5.1f}M / {target_tokens/1e6:.0f}M tok ({total_toks/dt/1e6:.2f}M tok/s)", flush=True)

    full = np.concatenate(chunks)
    if len(full) > target_tokens:
        full = full[:target_tokens]
    hdr = struct.pack("<IIIIQ40s", BTOK_MAGIC, BTOK_VERSION, VOCAB_SIZE, BTOK_DTYPE_U16, len(full), b"\x00" * 40)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        full.tofile(f)
    os.replace(tmp, out_path)
    dt = max(0.5, time.time() - t0)
    print(f"  [reasoning-py] Wrote {os.path.basename(out_path)} ({len(full)/1e6:.2f}M tok, {episodes} episodes in {dt:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
