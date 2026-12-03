# Braid

**A self-contained, single-binary C++/CUDA + Qt6 studio for [Kotodama Strands](https://huggingface.co/LuxiaSL/kotodama-strands-500m) multi-self language models.**

Zero Python. Zero PyTorch. Zero virtualenvs. Everything — SafeTensors mmap loading, SmolLM2 byte-level BPE tokenization, custom BF16/FP32 CUDA + cuBLAS forward & KV-cached decode kernels, 3D Optical Lenses, Per-Strand Affect steering, EGV Levers, native CUDA two-stage `grow_strands` training with `libpoppler-cpp` PDF ingestion, an embedded HTTP API (`--serve`), and an 8-tab Qt6 Quick desktop UI — compiles into a single **~1.7 MB** native binary (`/usr/bin/braid`).

---

## Multi-Filament Euler Toroidal Transformer

Braid extends Kotodama Strands with **weight-tied vertical ODE looping** ($\Delta t = \frac{1}{N-1}$) atop the horizontal braided strands, supporting both **Multi-Filament Braided Tori** (`strand`: $K$ individuated vertical loops over `L18..L29` coupled laterally by 4 `StrandLink`s on every lap before a single `L30` merge) and **Pinched Consensus Torus** (`torus`: `L30 → L10` consensus re-entry).

![Braid Multi-Filament Euler Toroidal Transformer — Grab, Drop, Glue Data-Flow Diagram](docs/toroidal_braid_gdg.svg)

---

## Architecture Highlights

- **Exact Kotodama Strands Math in Native CUDA (`kernels.cu`, `braid_engine.cpp`)**:
  - 40-layer GQA (`8Q / 4KV`, `d=1024`, `FFN=2816` SwiGLU, `QK-norm`, half-split FP32 `RoPE` $\theta=500000$, tied BF16 embeddings).
  - **Block Attention Residuals** (`[0, 4, 10, 18, 30, 36]`) with fused **2-step Simplex Energy Routing** (`rank=32`).
  - **`StrandDelta`** (`L10..L29`, rank 96 on `o, gate, up, down`) via strided batched cuBLAS GEMMs (`A`/`B` + `A_grow`/`B_grow`).
  - **Joint `StrandLink`** (`L11, 15, 19, 23, 26, 29`, `partners="all"`, tick-RoPE $\theta=10000$, `src_k`, `trunk_k`, gated values, null slot, `strand_hear`, `value_off`, exact `record_mass`).
  - **`StrandMerge`** (`L30`, smoothed softmax / `present` subset / manual `mix` voice dial).
  - **Full $O(T)$ KV Caching** across all 40 transformer layers **and** all 6 `StrandLink` layers for fast fronted & multi-self decoding.
- **Direct HuggingFace Cache + Auto-Download**: Reads `~/.cache/huggingface/hub/models--LuxiaSL--kotodama-strands-500m` directly via zero-copy `mmap` SafeTensors (and downloads `main`, `shared`, `private`, `trunk`, `ctrl` over HTTPS automatically if not yet cached).
- **8-Tab Native Desktop Workbench (Qt6 Quick + Omarchy live theme)**:
  1. **`[1] WEAVE`** — Real-time token streaming colored by winning self at Merge `L30`, live Voice Dial, and 4-way causal lesion matrix (`plain` vs `live` vs `cut` vs `no_deltas`).
  2. **`[2] SELVES`** — Multi-Self Memory Lab: give each self its own branch text & tick clock (`-1` trunk, `0/1/2` branches), inspect next-token recall & parallel continuations.
  3. **`[3] LINKS`** — Interactive $K \times K$ `strand_hear` matrix, `value_off` switches, and 6-layer live `LinkMassCanvas` attention-mass heatmaps.
  4. **`[4] LEVERS`** — Native CUDA orthogonal EGV Bank (`V7`, `Vrep⊥V7`, `Vmargin⊥`, `Veos⊥`) + `RankMe` / anisotropy geometric health telemetry.
  5. **`[5] LOGS`** — Live native CUDA engine console & embedded HTTP API status.
  6. **`[6] GROW`** — Native CUDA two-stage `grow_strands` trainer (`A_grow`, `B_grow`, `strand_embed_grow`, `StrandMerge`), `libpoppler-cpp` PDF/MD/TXT corpus reader with SHA1 cache & dotfile filtering, native `xdg-desktop-portal` file/folder picker, and live loss chart.
  7. **`[7] LENS`** — Interactive 3D **Surprisal Sphere** (3D PCA/SVD paths for every strand + Whole spine), Surprisal Waveform, Depth Bifurcation Ribbon (`L0→L39`), and Cohesion Matrix (cosine similarity + next-token JS divergence).
  8. **`[8] AFFECT`** — 8-axis contrastive Affect Bank (`warmth`, `curiosity`, `urgency`, `playful`, `certainty`, `melancholy`, `poetic`, `defiance`) across `L14, 18, 22, 26` with independent per-strand emotional steering and ensemble presets.

---

## Build & Install

### Dependencies (Arch Linux / Omarchy)
- `qt6-base`, `qt6-declarative`, `qt6-wayland`
- `cuda` (`/opt/cuda/bin/nvcc`, `libcudart`, `libcublas`)
- `poppler` (`libpoppler-cpp` for native PDF parsing)

### Compile Single Binary
```bash
./desktop/bin/build
```
This compiles `desktop/build/braid` (~1.7 MB, targeting `sm_75` and `sm_89`; edit `desktop/braid.pro` to add other CUDA SM architectures).

### Install as Arch Package (`/usr/bin/braid` + App Launcher Entry)
```bash
./desktop/bin/install
```

### Run
- **Desktop Studio**: `braid` (or launch **Braid** from your app launcher). Click **LAUNCH** in the top bar to load `kotodama-strands-500m@main` directly into CUDA memory (~1s).
- **Headless OpenAI + Strands API Server**:
  ```bash
  braid --serve --host 127.0.0.1 --port 8011 --revision main
  ```
  Endpoints: `/health`, `/v1/state`, `/v1/models`, `/v1/chat/completions`, `/v1/weave`, `/v1/selves`, `/v1/lesion`, `/v1/lens/trace`, `/v1/affect`, `/v1/affect/build`, `/v1/egv/build`, `/v1/strands`, `/v1/levers`, `/v1/model/switch`.

---

## Keyboard Shortcuts
- `1`–`8`: Switch tabs (`WEAVE`, `SELVES`, `LINKS`, `LEVERS`, `LOGS`, `GROW`, `LENS`, `AFFECT`)
- `L`: Launch / reload model
- `D`: Toggle right-hand control deck
- `?`: Show shortcut help
- `Ctrl+Q`: Quit

---

## License
MIT License — see [LICENSE](LICENSE).
