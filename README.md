# Braid

Native Linux/Omarchy Qt6 desktop runner, mechanistic interpretability workbench, and two-stage strand trainer for **Kotodama Strands** ([`anima-research/kotodama`](https://github.com/anima-research/kotodama), [`LuxiaSL/kotodama-strands-500m`](https://huggingface.co/LuxiaSL/kotodama-strands-500m)).

Braid runs plural language models whose middle layers split into multiple **selves** connected by cross-self attention **links** and a per-token **merge** choke point — letting you dial their voices, inspect inter-self attention mass, test causal lesions, build orthogonal steering levers, and grow brand-new selves from your own PDFs, textbooks, or novel characters on a single GPU.

## Features

- **5 Published HF Revisions + Local Grown Checkpoints**: Hot-swap between `main` (5 selves, +1 grown), `shared`, `private`, `trunk`, `ctrl`, and any local checkpoint grown in `checkpoints/` (~1.5 GiB VRAM in BF16).
- **`[1] WEAVE`**: Fronted generation with per-token `StrandMerge` (L30) self-attribution highlighting, live fronting share bar, hover `merge_w` + entropy inspection, and 1-click **4-Way Causal Lesion Compare** (`plain`, `links live`, `links cut`, `deltas off`).
- **`[2] SELVES`**: Multi-Self Memory Lab with shared trunk (`tick -1`) + per-self private text/ticks (`0/1/2`), planted-secret transfer presets, parallel top-k next-token distributions, and parallel continuations.
- **`[3] LINKS`**: Interactive $K \times K$ `strand_hear` reader × source hearing matrix (`ALL`, `RING`, `S0 BROADCAST`, `MUTE S0`, `ISOLATE ALL`), `link.value_off` value-only lesion switches, and a custom C++ 6-layer **Link Attention Mass** heatmap (`L11, L15, L19, L23, L26, L29` + Null Slot `Ø`).
- **`[4] LEVERS`**: On-the-fly Kotodama **EGV** builder (`V7` entropy, `Vrep⊥V7` anti-loop, `Vmargin⊥`, `Veos⊥` projected onto `Cov(h)` eigenband `[16, 256)`), block-persistent AttnRes write rules (`K` / `N` / `S`), `decode`/`uniform` span control, and live geometric health (`RankMe`, anisotropy, residual RMS).
- **`[5] LOGS`**: Live `braid-serve` console and OpenAI-compatible API (`/v1/completions`, `/v1/chat/completions`, default `:8011`) honoring Kotodama sampling laws.
- **`[6] GROW`**: Two-stage Strands trainer ([`server/braid_grow.py`](server/braid_grow.py)) with native `xdg-desktop-portal` folder/file picker, fast cached PyMuPDF textbook ingestion, multi-character novel scene tick-clock parsing, live loss curve, and 1-click hot-loading:
  - **Stage 1 (Private Identity)**: Freezes the trunk, links, and existing selves; trains only the new `*_grow` private deltas (`strand_cut = True`).
  - **Stage 2 (Join the Room)**: Keeps existing selves' private deltas frozen; unfreezes `strand_links` + `strand_merge` under `shared` or `private` memory policy with general-text replay.

## Quickstart

### Requirements
- Linux with an NVIDIA GPU (CUDA 12.8+, runs comfortably on 8–24 GB VRAM; ~1.5 GiB for inference, ~11 GiB for growing +2 selves alongside the server).
- [`uv`](https://docs.astral.sh/uv/) and Qt 6 (`qt6-base`, `qt6-declarative`, `qt6-wayland`, `qmake6`, `g++`).

### Install & Build
```bash
git clone https://github.com/MLTQ/braid.git
cd braid
./scripts/setup.sh
```

Run the desktop app directly:
```bash
./desktop/build/braid
```

Or install as a native Arch / Omarchy package (adds `braid` to `/usr/bin/braid` and the app launcher):
```bash
./desktop/bin/install
```

### CLI Usage

Start the inference + grow API server standalone:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  .venv/bin/python server/braid_serve.py --host 127.0.0.1 --port 8011 --revision main
```

Grow new selves from PDF textbooks or text folders via CLI:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  .venv/bin/python server/braid_grow.py \
  --base main --out finance-physics \
  --self "Finance=~/Documents/finance_pdfs" \
  --self "Physics=~/Documents/physics_pdfs" \
  --mode domain --memory-policy shared \
  --stage1-steps 300 --stage2-steps 150 --seq-len 512
```

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` – `6` | Switch workbench tabs (`Weave`, `Selves`, `Links`, `Levers`, `Logs`, `Grow`) |
| `L` | Toggle `LINKS LIVE` / `LINKS CUT` |
| `D` | Toggle Private Deltas `ON` / `OFF` |
| `R` | Restart `braid-serve` |
| `?` | Show shortcuts overlay |
| `Ctrl+Q` | Quit |

## Credits & License

- Built on the **Kotodama Strands** architecture and weights by Luxia & Anima Labs ([`anima-research/kotodama`](https://github.com/anima-research/kotodama)).
- Live Omarchy theme/rounding watcher pattern follows [Omacut](https://github.com/omacom-io/omacut) (MIT).
- Licensed under the [MIT License](LICENSE).
