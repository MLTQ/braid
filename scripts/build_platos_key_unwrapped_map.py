#!/usr/bin/env python3
"""
Unwrapped 360° Globe-to-Map Panoramic Relief Projection in Plato's Key External Middle-Space:
  - Unwraps the unit sphere S^2 around focal concept `c` in the FIXED ALIEN PLATONIC FRAME
    (LFM3-1.7B + RoBERTa-Base + BGE-Small) onto a flat equirectangular plane (Longitude × Latitude)
    so 100% of the semantic universe around `c` is visible simultaneously (zero back-side occlusion!).
  - Holds the Frozen Alien Platonic Target as a crisp cyan wireframe canopy directly above/overlaid
    on the plane (with an interactive Float Offset slider: 0.00 = exact overlay, +0.35 = floating blueprint).
  - Steps Braid Toroid-520M's Plato's-Key-mapped mid-layer Core terrain (Step 0 -> 71,000) live
    underneath it, colored by Match (Emerald) vs Over-shoot (Coral) vs Unbuilt Valley (Indigo)
    (or Relief Height / Liberal Art), plus a 1-click toggle to view the exact same data in 2D Flat
    Heatmap mode or 3D Tilted Relief Terrain mode!
"""
import json, math, os, time
import numpy as np
from scipy.linalg import orthogonal_procrustes

ANALYSIS_DIR = "/run/media/m/Akashic/ML/Braid/analysis"
PK_DIR = os.path.join(ANALYSIS_DIR, "platos_key")
EXT_NPZ = os.path.join(PK_DIR, "external_platonic_consensus.npz")
CORE_NPZ = os.path.join(PK_DIR, "braid_500m_midlayer_core.npz")
CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
ARTIFACT_DIR = "/home/m/.gemini/antigravity/brain/58ac4c98-0249-4324-9f82-b8f493b0973b"

ART_SHORT = ["Grammar", "Logic", "Rhetoric", "Arithmetic", "Geometry", "Harmonics", "Cosmology"]
ART_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#fb923c", "#f87171"]

FOCAL_CONCEPTS = [
    (304, "Newtonian Gravitation"),
    (263, "Fourier Transforms"),
    (228, "Quantum Mechanics"),
    (73,  "Boolean Logic Gates"),
    (269, "Transformers & Attention"),
    (317, "Astrophysics & Cosmology"),
]

STAGE_LABELS = [
    (0, "A: Grammar"), (5600, "B: Logic"), (10400, "A': Grammar*"), (16000, "B': Logic (N=3)"),
    (22400, "C: Rhetoric"), (27200, "B'': Logic (N=4)"), (33600, "C': Rhetoric*"),
    (40000, "D: Arithmetic"), (45600, "C''/E (N=6)"), (52000, "E: Geometry"),
    (57600, "D': Arith*"), (63200, "F: Harmonics"), (68000, "G: Cosmology"), (70400, "Tail: Balanced"),
]


def stage_for_step(step: int) -> str:
    lbl = STAGE_LABELS[0][1]
    for s, name in STAGE_LABELS:
        if step >= s:
            lbl = name
    return lbl


def prep_unit_center(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    return X - X.mean(axis=0, keepdims=True)


def unit_rows(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def platos_key_map(Z_src: np.ndarray, Z_tgt: np.ndarray):
    mu_s = Z_src.mean(axis=0, keepdims=True)
    mu_t = Z_tgt.mean(axis=0, keepdims=True)
    Xs = Z_src - mu_s
    Xt = Z_tgt - mu_t
    R, _ = orthogonal_procrustes(Xs, Xt)
    s = max(0.0, float(np.sum((Xs @ R) * Xt)) / (float(np.sum(Xs * Xs)) + 1e-12))
    return mu_t + s * (Xs @ R)


def sphere_grid(n_lon: int = 38, n_lat: int = 20):
    """Equirectangular grid of unit vectors on S^2: lon in [-pi, pi], lat in [-0.46*pi, 0.46*pi]."""
    lons = np.linspace(-math.pi, math.pi, n_lon)
    lats = np.linspace(-0.46 * math.pi, 0.46 * math.pi, n_lat)
    LL, BB = np.meshgrid(lons, lats, indexing="xy")  # [n_lat, n_lon]
    x = np.cos(BB) * np.cos(LL)
    y = np.cos(BB) * np.sin(LL)
    z = np.sin(BB)
    V = np.stack([x, y, z], axis=-1).reshape(-1, 3)  # [n_lat*n_lon, 3]
    return V, lons, lats


def vecs_to_lonlat(U: np.ndarray):
    """Map unit vectors [N, 3] -> (lon_norm in [-1, 1], lat_norm in [-1, 1])."""
    lon = np.arctan2(U[:, 1], U[:, 0]) / math.pi  # [-1, 1]
    lat = np.arcsin(np.clip(U[:, 2], -1.0, 1.0)) / (0.46 * math.pi)
    return lon, np.clip(lat, -1.0, 1.0)


def vmf_terrain(V_grid: np.ndarray, U_pts: np.ndarray, weights: np.ndarray, kappa: float = 12.0):
    """Smooth spherical von Mises-Fisher kernel elevation field on unwrapped S^2 grid."""
    dots = V_grid @ U_pts.T  # [G, N]
    K = np.exp(kappa * (dots - dots.max(axis=1, keepdims=True)))
    W = K / np.maximum(K.sum(axis=1, keepdims=True), 1e-12)
    return W @ weights


def main():
    t0 = time.time()
    ext = np.load(EXT_NPZ)
    core = np.load(CORE_NPZ)
    bank = json.load(open(CONCEPTS_PATH))
    pk_stats = json.load(open(os.path.join(PK_DIR, "platos_key_external_metrics.json")))
    concepts = bank["concepts"]
    C = len(concepts)

    Z_plato_full = ext["Z_plato"].astype(np.float64)
    # Center BOTH Alien & Braid identically (exact Plato's Key zero-centering!) before cosine affinity!
    U_plato_full = unit_rows(Z_plato_full - Z_plato_full.mean(axis=0, keepdims=True))
    k_vis = 32
    Z_plato_vis = Z_plato_full[:, :k_vis]

    steps = core["steps"].tolist()
    h_core_mean = core["h_core_n4_mean"]

    # Map every Braid checkpoint into Z_plato_vis via Plato's Key closed-form transition map
    mapped_steps = []
    for mi in range(len(steps)):
        X = prep_unit_center(h_core_mean[mi])
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        mapped_steps.append(platos_key_map(U[:, :k_vis] * S[:k_vis], Z_plato_vis))

    N_LON, N_LAT = 38, 20  # 760 vertices, 703 quads = 1,406 crisp lit triangles — silky 60fps!
    V_grid, lons, lats = sphere_grid(N_LON, N_LAT)

    concepts_out = {}
    for fc_idx, fc_short in FOCAL_CONCEPTS:
        others = [j for j in range(C) if j != fc_idx]
        cos_plato = (U_plato_full @ U_plato_full[fc_idx])[others]
        # Fixed local 3D tangent frame Q_p from Alien Platonic Consensus
        top60 = [others[i] for i in np.argsort(-cos_plato)[:60]]
        _, _, Vt_p = np.linalg.svd(Z_plato_vis[top60] - Z_plato_vis[fc_idx], full_matrices=False)
        Q_p = Vt_p[:3].T  # [32, 3]

        # Alien directions on S^2
        dZ_p = (Z_plato_vis[others] - Z_plato_vis[fc_idx]) @ Q_p
        U_p = dZ_p / np.maximum(np.linalg.norm(dZ_p, axis=1, keepdims=True), 1e-8)

        # Alien raw excess affinity above median (zero-calibrated, natural mountain range!)
        ex_p = np.maximum(0.0, cos_plato - float(np.median(cos_plato)))
        z_alien = vmf_terrain(V_grid, U_p, ex_p, kappa=11.0)
        # Scale Alien peak height cleanly to 1.0 (use EXACT same scale factor on Braid for honest comparison!)
        z_scale = float(z_alien.max()) + 1e-6
        z_alien_norm = z_alien / z_scale

        # Top 12 Alien mountain peak pins (fixed cities on the blueprint!)
        top12_loc = np.argsort(-cos_plato)[:12]
        lon_p, lat_p = vecs_to_lonlat(U_p[top12_loc])
        alien_pins = [
            {
                "cid": int(others[li]),
                "n": concepts[others[li]]["name"].split(":")[0][:26],
                "a": concepts[others[li]]["art_idx"],
                "lon": round(float(lon_p[k]), 3),
                "lat": round(float(lat_p[k]), 3),
                "zA": round(float(vmf_terrain(U_p[li : li + 1], U_p, ex_p, kappa=11.0)[0] / z_scale), 3),
            }
            for k, li in enumerate(top12_loc)
        ]

        plato_top32 = set(int(others[i]) for i in np.argsort(-cos_plato)[:32])

        frames = []
        for mi, st in enumerate(steps):
            Zm = mapped_steps[mi]
            # Exact apples-to-apples centered cosine (removes uncentered Transformer cone offset!)
            U_br = unit_rows(prep_unit_center(h_core_mean[mi]))
            cos_br = (U_br @ U_br[fc_idx])[others]
            ex_br = np.maximum(0.0, cos_br - float(np.median(cos_br)))

            # Use Braid's Plato's-Key-mapped directions in the Alien frame Q_p!
            dZ_b = (Zm[others] - Zm[fc_idx]) @ Q_p
            U_b = dZ_b / np.maximum(np.linalg.norm(dZ_b, axis=1, keepdims=True), 1e-8)

            z_br = vmf_terrain(V_grid, U_b, ex_br, kappa=11.0)
            # Normalize Braid terrain using the SAME linear scale derived from peak dynamic range
            # Wait: check ratio of ex_br.max() to ex_p.max()! Keep Braid scaled by its own fixed final-step scale
            # OR by the exact shared cosine excess scale `z_scale` so Step 0 stays genuinely flat!
            # Using shared scale `z_scale` means Step 0 (tiny random excess) is truly flat, and peaks grow organically!
            z_br_norm = np.clip(z_br / z_scale, 0.0, 1.35)

            # Quantitative topographic match between Braid map and Alien blueprint!
            r_corr = float(np.corrcoef(z_br_norm, z_alien_norm)[0, 1]) if z_br_norm.std() > 1e-6 else 0.0
            rmse = float(np.sqrt(np.mean((z_br_norm - z_alien_norm) ** 2)))
            # Measure how tall Braid's map is at the 12 Alien peaks vs in the Alien flat valleys!
            peak_vals = [float(vmf_terrain(U_p[li : li + 1], U_b, ex_br, kappa=11.0)[0] / z_scale) for li in top12_loc]
            valley_mask = z_alien_norm < np.percentile(z_alien_norm, 25)
            peak_mask = z_alien_norm > np.percentile(z_alien_norm, 80)
            peak_contrast = float(z_br_norm[peak_mask].mean() - z_br_norm[valley_mask].mean())

            # Track top 12 Braid peaks on the map (marked Matched vs Idiosyncratic!)
            top12_b = np.argsort(-cos_br)[:12]
            lon_b, lat_b = vecs_to_lonlat(U_b[top12_b])
            braid_peaks = [
                {
                    "n": concepts[others[li]]["name"].split(":")[0][:24],
                    "a": concepts[others[li]]["art_idx"],
                    "lon": round(float(lon_b[k]), 3),
                    "lat": round(float(lat_b[k]), 3),
                    "zB": round(float(min(1.35, vmf_terrain(U_b[li : li + 1], U_b, ex_br, kappa=11.0)[0] / z_scale)), 3),
                    "match": int(others[li]) in plato_top32,
                }
                for k, li in enumerate(top12_b)
            ]

            frames.append({
                "step": st,
                "stage": stage_for_step(st),
                "zB": np.round(z_br_norm, 3).tolist(),
                "pinZB": [round(min(1.35, v), 3) for v in peak_vals],
                "bPeaks": braid_peaks,
                "corr": round(r_corr, 3),
                "rmse": round(rmse, 3),
                "contrast": round(peak_contrast, 3),
                "maxH": round(float(z_br_norm.max()), 3),
            })

        print(
            f"  [Unwrapped Map | {fc_short:24s}] Spatial r(Braid, Alien): "
            f"0={frames[0]['corr']:+.2f} -> 1k={frames[1]['corr']:+.2f} -> 5k={frames[4]['corr']:+.2f} -> "
            f"28k={frames[11]['corr']:+.2f} -> 71k={frames[-1]['corr']:+.2f} | RMSE: {frames[0]['rmse']:.2f} -> {frames[-1]['rmse']:.2f}"
        )
        concepts_out[str(fc_idx)] = {
            "short": fc_short,
            "full_name": concepts[fc_idx]["name"],
            "art": ART_SHORT[concepts[fc_idx]["art_idx"]],
            "zAlien": np.round(z_alien_norm, 3).tolist(),
            "alienPins": alien_pins,
            "frames": frames,
        }

    # Global Plato's Key metrics per step for sidebar bars
    g_frames = []
    ac = pk_stats["alien_lfm3_ceiling_r2"]
    er = pk_stats["ext_platos_key_r2"]
    for i, st in enumerate(steps):
        g_frames.append({
            "step": st,
            "mnn15": round(100.0 * pk_stats["mnn15_plato"][i], 1),
            "cka": round(pk_stats["cka_plato"][i], 3),
            "r1": round(max(0.0, er["Alien PC 1–4 (Macro)"][i]) / max(ac["Alien PC 1–4 (Macro)"], 1e-6), 3),
            "r2": round(max(0.0, er["Alien PC 5–16 (Meso)"][i]) / max(ac["Alien PC 5–16 (Meso)"], 1e-6), 3),
            "r3": round(max(0.0, er["Alien PC 17–64 (Greebles)"][i]) / max(ac["Alien PC 17–64 (Greebles)"], 1e-6), 3),
            "r1_raw": round(er["Alien PC 1–4 (Macro)"][i], 2),
            "r2_raw": round(er["Alien PC 5–16 (Meso)"][i], 2),
            "r3_raw": round(er["Alien PC 17–64 (Greebles)"][i], 2),
        })

    payload = {
        "nLon": N_LON,
        "nLat": N_LAT,
        "arts": ART_SHORT,
        "artColors": ART_COLORS,
        "focalList": [{"id": str(i), "short": s} for i, s in FOCAL_CONCEPTS],
        "globalFrames": g_frames,
        "concepts": concepts_out,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Braid Toroid-520M — Unwrapped 360° Plato's Key Topographic Relief Map</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #060911; color: #e2e8f0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
    overflow: hidden; height: 100vh; display: flex; flex-direction: column;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    padding: 10px 18px; background: #0c1220; border-bottom: 1px solid #1e293b;
  }}
  header h1 {{ font-size: 15px; font-weight: 700; color: #f8fafc; }}
  header .sub {{ font-size: 11.5px; color: #94a3b8; margin-top: 2px; }}
  .pills {{ display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
  .pill {{
    background: #141e33; border: 1px solid #2b3c5a; color: #cbd5e1;
    padding: 6px 11px; border-radius: 6px; font-size: 11.5px; font-weight: 600; cursor: pointer; transition: all .15s;
  }}
  .pill:hover {{ border-color: #38bdf8; color: #fff; }}
  .pill.active {{ background: #0ea5e9; border-color: #38bdf8; color: #04101c; font-weight: 700; }}
  main {{ flex: 1; display: flex; position: relative; overflow: hidden; }}
  #wrap {{ flex: 1; position: relative; cursor: grab; background: radial-gradient(circle at 50% 42%, #111b30 0%, #060911 74%); }}
  #wrap:active {{ cursor: grabbing; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  #hud {{
    position: absolute; top: 14px; left: 16px; pointer-events: none;
    background: rgba(9, 15, 27, 0.85); border: 1px solid #263754; border-radius: 8px; padding: 9px 13px; max-width: 440px;
  }}
  #hud .ht {{ font-size: 13px; font-weight: 700; color: #f8fafc; }}
  #hud .hd {{ font-size: 11px; color: #94a3b8; margin-top: 3px; line-height: 1.4; }}
  #tip {{
    position: absolute; pointer-events: none; display: none;
    background: rgba(7, 11, 20, 0.96); border: 1px solid #38bdf8; border-radius: 8px;
    padding: 8px 11px; font-size: 11.5px; max-width: 280px; z-index: 25; box-shadow: 0 8px 24px rgba(0,0,0,0.65);
  }}
  aside {{
    width: 335px; background: #0b111e; border-left: 1px solid #1e293b;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto;
  }}
  .card {{ background: #101829; border: 1px solid #1e2c44; border-radius: 8px; padding: 10px 12px; }}
  .card h3 {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.85px; color: #94a3b8; margin-bottom: 7px; }}
  select {{
    width: 100%; background: #0a101d; color: #f8fafc; border: 1px solid #2d3f5e;
    border-radius: 6px; padding: 6px 8px; font-size: 12px; cursor: pointer;
  }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .stat {{ background: #090e19; padding: 6px 8px; border-radius: 6px; border: 1px solid #192438; }}
  .stat .k {{ font-size: 10px; color: #64748b; }}
  .stat .v {{ font-size: 14px; font-weight: 700; color: #f8fafc; margin-top: 1px; font-variant-numeric: tabular-nums; }}
  .bar-row {{ display: flex; align-items: center; gap: 6px; margin-bottom: 5px; font-size: 11px; }}
  .bar-lbl {{ width: 92px; color: #cbd5e1; white-space: nowrap; }}
  .bar-bg {{ flex: 1; height: 8px; background: #070b14; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.12s; }}
  .bar-val {{ width: 46px; text-align: right; color: #94a3b8; font-variant-numeric: tabular-nums; }}
  .slider-row {{ display: flex; align-items: center; gap: 8px; font-size: 11.5px; color: #cbd5e1; margin-bottom: 6px; }}
  .slider-row input {{ flex: 1; accent-color: #38bdf8; cursor: pointer; }}
  .chk {{ display: flex; align-items: center; gap: 6px; font-size: 11.5px; color: #cbd5e1; margin-bottom: 5px; cursor: pointer; }}
  footer {{
    background: #0c1220; border-top: 1px solid #1e293b; padding: 10px 18px;
    display: flex; align-items: center; gap: 14px;
  }}
  #playBtn {{
    background: #10b981; color: #04101c; border: none; border-radius: 6px;
    padding: 7px 14px; font-weight: 700; font-size: 12px; cursor: pointer; min-width: 74px;
  }}
  #scrub {{ flex: 1; accent-color: #10b981; cursor: pointer; }}
  #stepTxt {{ font-variant-numeric: tabular-nums; font-size: 13px; font-weight: 700; min-width: 210px; text-align: right; color: #f8fafc; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Unwrapped 360° Plato's Key Topographic Map — All Directions Visible Simultaneously</h1>
    <div class="sub">Equirectangular Unwrap (Longitude × Latitude) of Alien Platonic Sphere · Cyan Wireframe = Frozen LFM3+RoBERTa+BGE Blueprint · Lit Surface = Braid 520M Core</div>
  </div>
  <div class="pills">
    <button class="pill active" data-col="residual">Color: Blueprint Fit (Match/Err)</button>
    <button class="pill" data-col="height">Color: Elevation Relief</button>
    <span style="width:6px"></span>
    <button class="pill" data-cam="iso">View: Panoramic 3D</button>
    <button class="pill" data-cam="top">View: Top-Down Flat</button>
    <button class="pill" data-cam="side">View: Horizon Profile</button>
  </div>
</header>

<main>
  <div id="wrap">
    <canvas id="cv"></canvas>
    <div id="hud">
      <div class="ht" id="hudTitle">—</div>
      <div class="hd">
        <b>Full 360° × 180° unwrapped semantic map</b> around one concept (zero back-side occlusion!).<br>
        <span style="color:#38bdf8"><b>Cyan Wireframe Canopy</b></span> = Frozen Alien Target (LFM3+RoBERTa+BGE) ·
        <span style="color:#10b981"><b>Emerald</b></span> = Locked on Blueprint ·
        <span style="color:#f43f5e"><b>Coral</b></span> = Overshoot ·
        <span style="color:#818cf8"><b>Indigo</b></span> = Unbuilt Valley.
      </div>
    </div>
    <div id="tip"></div>
  </div>
  <aside>
    <div class="card">
      <h3>Focal Concept (Map Center)</h3>
      <select id="cSel"></select>
      <div id="stageLbl" style="font-size:12px;font-weight:700;color:#10b981;margin-top:8px;">—</div>
    </div>
    <div class="card">
      <h3>360° Topographic Lock-In</h3>
      <div class="grid2" id="stats"></div>
    </div>
    <div class="card">
      <h3>Wireframe Canopy Controls</h3>
      <div class="slider-row">
        <span style="width:94px">Canopy Float</span>
        <input id="floatSl" type="range" min="-0.35" max="0.55" step="0.02" value="0.22">
        <span id="floatVal" style="width:38px;text-align:right">+0.22</span>
      </div>
      <div class="slider-row">
        <span style="width:94px">Relief Height</span>
        <input id="heightSl" type="range" min="0.35" max="1.60" step="0.05" value="0.95">
        <span id="heightVal" style="width:38px;text-align:right">0.95×</span>
      </div>
      <label class="chk"><input type="checkbox" id="chkAlien" checked> Frozen Alien Target Wireframe Canopy</label>
      <label class="chk"><input type="checkbox" id="chkTethers" checked> Vertical Error-Drop Tethers (12 Alien Peaks)</label>
      <label class="chk"><input type="checkbox" id="chkBraidGrid" checked> Braid Terrain Contour Mesh Lines</label>
      <label class="chk"><input type="checkbox" id="chkLabels" checked> Alien Mountain Peak Labels (Cities)</label>
      <label class="chk"><input type="checkbox" id="chkBPeaks"> Braid's Own Top-12 Peak Pins (✓ / ✕)</label>
    </div>
    <div class="card">
      <h3>External Alien Band Lock-In (% LFM3)</h3>
      <div id="bandBars"></div>
    </div>
  </aside>
</main>

<footer>
  <button id="playBtn">▶ Play</button>
  <input id="scrub" type="range" min="0" max="19" value="19">
  <div id="stepTxt">Step 71,000</div>
</footer>

<script>
const D = {json.dumps(payload, separators=(",", ":"))};

let conceptKey = D.focalList[0].id;
let frameIdx = D.globalFrames.length - 1;
let colorMode = "residual"; // "residual" or "height"
let playing = false;
// Nice panoramic tilted 3D relief angle (user can drag to orbit freely!)
let yaw = -0.32, pitch = 0.68, zoom = 1.04;
let dragging = false, lx = 0, ly = 0;
let hoverPins = [];

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const wrap = document.getElementById("wrap");
const scrub = document.getElementById("scrub");
const cSel = document.getElementById("cSel");
const tip = document.getElementById("tip");
const floatSl = document.getElementById("floatSl");
const heightSl = document.getElementById("heightSl");

D.focalList.forEach(f => {{
  const o = document.createElement("option"); o.value = f.id; o.textContent = f.short; cSel.appendChild(o);
}});
scrub.max = D.globalFrames.length - 1;
scrub.value = frameIdx;

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  cv.width = wrap.clientWidth * dpr;
  cv.height = wrap.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener("resize", resize);
resize();

const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const norm = a => {{ const l = Math.hypot(a[0], a[1], a[2]) || 1e-9; return [a[0]/l, a[1]/l, a[2]/l]; }};

const L1 = norm([-0.45, 0.78, 0.55]);
const L2 = norm([0.70, -0.25, -0.55]);
const H1 = norm([-0.45, 0.78, 1.55]);

function shade(rgb, nView, alpha=0.95) {{
  const d1 = Math.max(0, dot(nView, L1));
  const d2 = Math.max(0, dot(nView, L2));
  const spec = Math.pow(Math.max(0, dot(nView, H1)), 22) * 55;
  const r = Math.min(255, rgb[0]*(0.28 + 0.76*d1) + 22*d2 + spec);
  const g = Math.min(255, rgb[1]*(0.30 + 0.74*d1) + 42*d2 + spec);
  const b = Math.min(255, rgb[2]*(0.34 + 0.72*d1) + 72*d2 + spec);
  return `rgba(${{r|0}},${{g|0}},${{b|0}},${{alpha}})`;
}}

function heightColor(z) {{
  const t = Math.max(0, Math.min(1, z));
  if (t < 0.35) {{ const u = t/0.35; return [18+u*22, 32+u*108, 88+u*92]; }}
  if (t < 0.72) {{ const u = (t-0.35)/0.37; return [40+u*200, 140+u*60, 180-u*125]; }}
  const u = (t-0.72)/0.28; return [240+u*15, 200+u*45, 55+u*175];
}}

function residualColor(zB, zA) {{
  // Emerald when Braid locks onto Alien height; Coral when Braid overshoots; Indigo when Alien peak is still unbuilt!
  const diff = zB - zA; // positive = overshoot, negative = underbuilt
  const ad = Math.abs(diff);
  const peakBoost = Math.min(1, zA * 1.4);
  if (ad < 0.14) {{
    // Locked on blueprint! Brighter emerald on mountain ridges, deeper teal in matched flat plains
    const u = 1 - ad / 0.14;
    return [18 + 12*peakBoost, 92 + 115*u*(0.45 + 0.55*peakBoost), 95 + 55*u];
  }}
  if (diff > 0) {{
    // Braid idiosyncratic overshoot -> warm coral/amber
    const u = Math.min(1, (diff - 0.14) / 0.40);
    return [140 + 110*u, 90 - 20*u, 90 - 20*u];
  }}
  // Unbuilt Alien mountain -> cool indigo/violet warning
  const u = Math.min(1, (-diff - 0.14) / 0.45);
  return [45 + 75*u, 55 + 45*u, 130 + 115*u];
}}

// World coordinates: X = longitude [-1.65..+1.65], Z = latitude [-0.92..+0.92], Y = elevation (UP!)
function rotWorld(p) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = p[0]*cy - p[2]*sy;
  const z1 = p[0]*sy + p[2]*cy;
  const y2 = p[1]*cp - z1*sp;
  const z2 = p[1]*sp + z1*cp;
  return [x1, y2, z2];
}}
function proj(pv, W, H) {{
  const persp = 5.4 / (5.4 - pv[2]);
  const sc = Math.min(W, H) * 0.30 * zoom * persp;
  return [W*0.5 + pv[0]*sc, H*0.54 - pv[1]*sc, pv[2], persp];
}}

function barRow(lbl, frac, col, txt) {{
  const p = Math.max(0, Math.min(100, frac * 100));
  return `<div class="bar-row"><div class="bar-lbl">${{lbl}}</div><div class="bar-bg"><div class="bar-fill" style="width:${{p.toFixed(1)}}%;background:${{col}}"></div></div><div class="bar-val">${{txt}}</div></div>`;
}}

function updateUI() {{
  const cObj = D.concepts[conceptKey];
  const f = cObj.frames[frameIdx];
  const gf = D.globalFrames[frameIdx];
  document.getElementById("stepTxt").textContent = `Step ${{f.step.toLocaleString()}} (${{(f.step/800).toFixed(1)}}%)`;
  document.getElementById("stageLbl").textContent = f.stage;
  document.getElementById("hudTitle").textContent = `${{cObj.short}} — 360° Map Spatial Correlation r = ${{f.corr >= 0 ? "+" : ""}}${{f.corr.toFixed(2)}}`;

  const sb = (k, v) => `<div class="stat"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`;
  document.getElementById("stats").innerHTML =
    sb("360° Map Corr (r)", (f.corr >= 0 ? "+" : "") + f.corr.toFixed(3)) +
    sb("Blueprint RMSE", f.rmse.toFixed(3)) +
    sb("Peak Contrast", (f.contrast >= 0 ? "+" : "") + f.contrast.toFixed(3)) +
    sb("Global Mutual-15NN", gf.mnn15 + "%");

  document.getElementById("bandBars").innerHTML =
    barRow("Alien PC 1–4", gf.r1, "#38bdf8", `R²=${{gf.r1_raw}}`) +
    barRow("Alien PC 5–16", gf.r2, "#a78bfa", `R²=${{gf.r2_raw}}`) +
    barRow("Alien PC 17–64", gf.r3, "#fbbf24", `R²=${{gf.r3_raw}}`);
}}

document.querySelectorAll("[data-col]").forEach(b => b.onclick = () => {{
  document.querySelectorAll("[data-col]").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); colorMode = b.dataset.col;
}});
document.querySelectorAll("[data-cam]").forEach(b => b.onclick = () => {{
  const m = b.dataset.cam;
  if (m === "iso") {{ yaw = -0.32; pitch = 0.68; zoom = 1.04; }}
  else if (m === "top") {{ yaw = 0.0; pitch = 1.48; zoom = 1.05; }}
  else {{ yaw = 0.0; pitch = 0.16; zoom = 1.12; }}
}});
floatSl.oninput = () => {{
  const v = parseFloat(floatSl.value);
  document.getElementById("floatVal").textContent = (v >= 0 ? "+" : "") + v.toFixed(2);
}};
heightSl.oninput = () => {{
  document.getElementById("heightVal").textContent = parseFloat(heightSl.value).toFixed(2) + "×";
}};
cSel.onchange = () => {{ conceptKey = cSel.value; updateUI(); }};
scrub.oninput = () => {{ frameIdx = parseInt(scrub.value); updateUI(); }};
document.getElementById("playBtn").onclick = () => {{
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "⏸ Pause" : "▶ Play";
  if (playing && frameIdx >= parseInt(scrub.max)) {{ frameIdx = 0; scrub.value = 0; updateUI(); }}
}};

wrap.onmousedown = e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }};
window.onmouseup = () => {{ dragging = false; }};
window.onmousemove = e => {{
  if (dragging) {{
    yaw += (e.clientX - lx) * 0.007;
    pitch = Math.max(0.05, Math.min(1.52, pitch + (e.clientY - ly) * 0.007));
    lx = e.clientX; ly = e.clientY;
  }}
  const rect = cv.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = -1, bestD = 196;
  for (let i = 0; i < hoverPins.length; i++) {{
    const dx = hoverPins[i].sx - mx, dy = hoverPins[i].sy - my;
    if (dx*dx + dy*dy < bestD) {{ bestD = dx*dx + dy*dy; best = i; }}
  }}
  if (best >= 0) {{
    const p = hoverPins[best];
    tip.style.display = "block";
    tip.style.left = Math.min(rect.width - 285, mx + 14) + "px";
    tip.style.top = Math.max(8, my - 12) + "px";
    tip.innerHTML = `<div style="font-weight:700;color:#f8fafc">${{p.n}}</div>` +
      `<div style="color:${{D.artColors[p.a]}};margin-top:2px">${{D.arts[p.a]}}</div>` +
      `<div style="color:#94a3b8;margin-top:3px">${{p.desc}}</div>`;
  }} else {{
    tip.style.display = "none";
  }}
}};
wrap.onwheel = e => {{
  e.preventDefault();
  zoom = Math.max(0.55, Math.min(2.5, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
}};

const SX = 1.65, SZ = 0.92;
const NLON = D.nLon, NLAT = D.nLat;

let lastTick = 0;
function draw(ts) {{
  if (playing && ts - lastTick > 260) {{
    lastTick = ts;
    const mx = parseInt(scrub.max);
    if (frameIdx < mx) {{ frameIdx++; scrub.value = frameIdx; updateUI(); }}
    else {{ playing = false; document.getElementById("playBtn").textContent = "▶ Play"; }}
  }}

  const W = wrap.clientWidth, H = wrap.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const cObj = D.concepts[conceptKey];
  const f = cObj.frames[frameIdx];
  const floatOff = parseFloat(floatSl.value);
  const hScale = parseFloat(heightSl.value) * 0.85;
  const yBase = -0.35;

  // 1. Subtle flat zero-altitude reference frame (Longitude × Latitude map border + compass labels)
  const corners = [[-SX, yBase, -SZ], [SX, yBase, -SZ], [SX, yBase, SZ], [-SX, yBase, SZ]].map(p => proj(rotWorld(p), W, H));
  ctx.strokeStyle = "rgba(148,163,184,0.28)";
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  corners.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
  ctx.closePath(); ctx.stroke();

  ctx.font = "600 10px Inter, sans-serif";
  ctx.fillStyle = "rgba(148,163,184,0.55)";
  const lWest = proj(rotWorld([-SX-0.12, yBase, 0]), W, H);
  const lEast = proj(rotWorld([SX+0.06, yBase, 0]), W, H);
  const lNorth = proj(rotWorld([0, yBase, -SZ-0.10]), W, H);
  const lSouth = proj(rotWorld([0, yBase, SZ+0.12]), W, H);
  ctx.fillText("−180°", lWest[0]-18, lWest[1]);
  ctx.fillText("+180°", lEast[0], lEast[1]);
  ctx.fillText("North Pole (+90°)", lNorth[0]-36, lNorth[1]);
  ctx.fillText("South Pole (−90°)", lSouth[0]-36, lSouth[1]);

  // 2. Precompute rotated/projected grid vertices for Braid Terrain & Alien Wireframe Canopy
  const rB = new Array(NLON * NLAT), pB = new Array(NLON * NLAT);
  const rA = new Array(NLON * NLAT), pA = new Array(NLON * NLAT);
  for (let j = 0; j < NLAT; j++) {{
    const zCoord = -SZ + (2 * SZ * j) / (NLAT - 1);
    for (let i = 0; i < NLON; i++) {{
      const xCoord = -SX + (2 * SX * i) / (NLON - 1);
      const idx = j * NLON + i;
      const yb = yBase + f.zB[idx] * hScale;
      const ya = yBase + floatOff + cObj.zAlien[idx] * hScale;
      const rb = rotWorld([xCoord, yb, zCoord]);
      const ra = rotWorld([xCoord, ya, zCoord]);
      rB[idx] = rb; pB[idx] = proj(rb, W, H);
      rA[idx] = ra; pA[idx] = proj(ra, W, H);
    }}
  }}

  const drawAlienBelow = floatOff < 0;
  function drawAlienWireframe() {{
    if (!document.getElementById("chkAlien").checked) return;
    ctx.lineWidth = 0.85;
    // Draw latitude lines (every 2nd) & longitude lines (every 2nd) for crystal-clear topographic grid!
    for (let j = 0; j < NLAT; j += 2) {{
      ctx.beginPath();
      for (let i = 0; i < NLON; i++) {{
        const p = pA[j * NLON + i];
        i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]);
      }}
      ctx.strokeStyle = "rgba(56, 189, 248, 0.46)";
      ctx.stroke();
    }}
    for (let i = 0; i < NLON; i += 2) {{
      ctx.beginPath();
      for (let j = 0; j < NLAT; j++) {{
        const p = pA[j * NLON + i];
        j === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]);
      }}
      ctx.strokeStyle = "rgba(56, 189, 248, 0.36)";
      ctx.stroke();
    }}
  }}

  if (drawAlienBelow) drawAlienWireframe();

  // 3. Draw Braid's Solid Lit Panoramic Relief Terrain (painter's sorted quads!)
  const quads = [];
  for (let j = 0; j < NLAT - 1; j++) {{
    for (let i = 0; i < NLON - 1; i++) {{
      const i00 = j*NLON + i, i10 = i00 + 1, i01 = i00 + NLON, i11 = i01 + 1;
      const v00 = rB[i00], v10 = rB[i10], v01 = rB[i01], v11 = rB[i11];
      let n = norm(cross(sub(v01, v00), sub(v10, v00)));
      if (n[2] < 0) n = [-n[0], -n[1], -n[2]];
      const cz = 0.25 * (v00[2] + v10[2] + v01[2] + v11[2]);
      const zb = 0.25 * (f.zB[i00] + f.zB[i10] + f.zB[i01] + f.zB[i11]);
      const za = 0.25 * (cObj.zAlien[i00] + cObj.zAlien[i10] + cObj.zAlien[i01] + cObj.zAlien[i11]);
      const rgb = colorMode === "residual" ? residualColor(zb, za) : heightColor(zb);
      quads.push({{ z: cz, n, pts: [pB[i00], pB[i10], pB[i11], pB[i01]], rgb }});
    }}
  }}
  quads.sort((a, b) => a.z - b.z);

  const showGrid = document.getElementById("chkBraidGrid").checked;
  for (const q of quads) {{
    ctx.beginPath();
    ctx.moveTo(q.pts[0][0], q.pts[0][1]);
    ctx.lineTo(q.pts[1][0], q.pts[1][1]);
    ctx.lineTo(q.pts[2][0], q.pts[2][1]);
    ctx.lineTo(q.pts[3][0], q.pts[3][1]);
    ctx.closePath();
    ctx.fillStyle = shade(q.rgb, q.n, 0.92);
    ctx.fill();
    if (showGrid) {{
      ctx.strokeStyle = "rgba(15, 23, 42, 0.25)";
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }}
  }}

  if (!drawAlienBelow) drawAlienWireframe();

  // 4. Vertical Error-Drop Tethers & Peak Labels for the 12 Frozen Alien Platonic Cities!
  hoverPins = [];
  const showTethers = document.getElementById("chkTethers").checked;
  const showLabels = document.getElementById("chkLabels").checked;
  ctx.font = "600 10px Inter, sans-serif";

  cObj.alienPins.forEach((pin, k) => {{
    const wx = pin.lon * SX;
    const wz = pin.lat * SZ;
    const yb = yBase + f.pinZB[k] * hScale;
    const ya = yBase + floatOff + pin.zA * hScale;
    const pb = proj(rotWorld([wx, yb, wz]), W, H);
    const pa = proj(rotWorld([wx, ya, wz]), W, H);
    const err = Math.abs(f.pinZB[k] - pin.zA);
    const matched = err < 0.16;

    if (showTethers) {{
      ctx.strokeStyle = matched ? "rgba(16, 185, 129, 0.85)" : "rgba(244, 63, 94, 0.72)";
      ctx.lineWidth = matched ? 1.8 : 1.3;
      ctx.setLineDash(matched ? [] : [3, 3]);
      ctx.beginPath(); ctx.moveTo(pb[0], pb[1]); ctx.lineTo(pa[0], pa[1]); ctx.stroke();
      ctx.setLineDash([]);
    }}
    // Alien canopy target node (cyan ring)
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.arc(pa[0], pa[1], 3.8, 0, Math.PI*2); ctx.stroke();
    // Braid surface node (emerald if locked, coral if far)
    ctx.fillStyle = matched ? "#10b981" : "#f43f5e";
    ctx.beginPath(); ctx.arc(pb[0], pb[1], 3.4, 0, Math.PI*2); ctx.fill();

    hoverPins.push({{
      sx: pa[0], sy: pa[1], n: pin.n, a: pin.a,
      desc: `Alien Target Peak: zA=${{pin.zA}} · Braid Surface here: zB=${{f.pinZB[k]}} (Δ=${{(f.pinZB[k]-pin.zA).toFixed(2)}})`
    }});

    if (showLabels && k < 9) {{
      const tw = ctx.measureText(pin.n).width;
      ctx.fillStyle = "rgba(6,9,17,0.82)";
      ctx.fillRect(pa[0] + 6, pa[1] - 8, tw + 7, 14);
      ctx.strokeStyle = matched ? "#10b981" : "#38bdf8"; ctx.lineWidth = 0.8;
      ctx.strokeRect(pa[0] + 6, pa[1] - 8, tw + 7, 14);
      ctx.fillStyle = matched ? "#d1fae5" : "#e0f2fe";
      ctx.fillText(pin.n, pa[0] + 9, pa[1] + 2.5);
    }}
  }});

  // 5. Optional Braid Top-12 Peak Pins (shows where Braid's own peaks currently sit!)
  if (document.getElementById("chkBPeaks").checked) {{
    f.bPeaks.forEach(bp => {{
      const pb = proj(rotWorld([bp.lon * SX, yBase + bp.zB * hScale, bp.lat * SZ]), W, H);
      ctx.fillStyle = bp.match ? "#10b981" : "#f43f5e";
      ctx.beginPath(); ctx.arc(pb[0], pb[1], 4.2, 0, Math.PI*2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.0; ctx.stroke();
      hoverPins.push({{
        sx: pb[0], sy: pb[1], n: bp.n, a: bp.a,
        desc: `Braid Mapped Peak (zB=${{bp.zB}}) · ${{bp.match ? "✓ Mutual-32NN Match" : "✕ Idiosyncratic"}}`
      }});
    }});
  }}

  requestAnimationFrame(draw);
}}

updateUI();
requestAnimationFrame(draw);
</script>
</body>
</html>
"""
    out_html = os.path.join(ARTIFACT_DIR, "platos_key_unwrapped_map.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nSAVED Unwrapped 360° Plato's Key Map -> {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
