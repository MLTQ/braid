#!/usr/bin/env python3
"""
Build the Relational Neighborhood Concave Hull Studio (`relational_concave_hull.html`):
  "Concepts are defined by their relationships to other concepts."

Exact geometric construction around a single focal concept `c` at origin (0,0,0):
  1. Start with a minimal 12-vertex icosahedron "unsculpted base shell" at radius R_base.
  2. At each training step t (36 frames across Step 0 -> 71,000), every neighbor concept j
     whose excess semantic affinity `margin_j(t) = cos(h_c(t), h_j(t)) - mean_cos(t)` crosses
     the shell threshold `Delta` (selectable: Tight 0.28 / Balanced 0.22 / Wide 0.16)
     ENTERS the hull as an active vertex! Concepts that weaken below `Delta` DETACH and exit!
  3. Triangulate active concept vertices + unobstructed base-shell anchors on S^2 via exact
     Spherical Delaunay (`scipy.spatial.ConvexHull` on unit sphere directions), then lift
     every vertex to its true relational radius -> a genuinely CONCAVE watertight 3D mesh
     whose vertex count, topology, facets, and concavity literally evolve as concepts join/leave!
  4. Supports TWO physically faithful radial conventions:
       - "Affinity Spires" (Outward): stronger relationship pushes vertex outward into a crystal spire
       - "Metric Shell Capture" (Inward): stronger relationship pulls vertex inward from translucent
         horizon sphere, carving concave pockets toward the focal concept at the center!
"""
import json, math, os, time
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import ConvexHull

ANALYSIS_DIR = "/run/media/m/Akashic/ML/Braid/analysis"
NPZ_MAIN = os.path.join(ANALYSIS_DIR, "toroid_500m_trajectories.npz")
MANIFEST_MAIN = os.path.join(ANALYSIS_DIR, "manifest.json")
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

# 36 rich frames from primordial Step 0 -> Step 71,000 (every 1k early, every 2k mid/late)
FRAMES_STEPS = [
    0, 1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000, 16000,
    18000, 20000, 22000, 24000, 26000, 28000, 30000, 32000, 34000, 36000, 38000, 40000,
    42000, 44000, 46000, 48000, 50000, 52000, 55000, 58000, 61000, 64000, 68000, 71000,
]

SHELL_PRESETS = [
    ("tight",    "Tight Shell (Δ ≥ +0.28)",    0.28),
    ("balanced", "Balanced Shell (Δ ≥ +0.22)", 0.22),
    ("wide",     "Wide Shell (Δ ≥ +0.16)",     0.16),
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


def unit_ico_verts():
    """12 vertices of regular unit icosahedron (unsculpted base shell anchors)."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    raw = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    V = np.array(raw, dtype=np.float64)
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def preprocess_unit(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float64)


def rgb_to_hex(rgb):
    r, g, b = [int(max(0, min(255, round(x)))) for x in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def build_concave_hull_frame(u_dirs_all, cos_all, margin_all, others_idx, concepts, delta, ico_v, prev_active_set):
    """
    Construct the exact watertight Spherical-Delaunay Concave Hull for active neighbor concepts
    with excess affinity `margin >= delta`.
    Returns both outward ('spires') and inward ('capture') radial positions per vertex!
    """
    active_mask = margin_all >= delta
    active_local = np.where(active_mask)[0]

    # Sort active concepts by strength descending (cap at 140 just in case for silky 60fps)
    if len(active_local) > 140:
        ord_a = np.argsort(-margin_all[active_local])[:140]
        active_local = active_local[ord_a]

    active_cids = [int(others_idx[li]) for li in active_local]
    active_set = set(active_cids)
    joined_ids = sorted(active_set - prev_active_set, key=lambda cid: -float(margin_all[others_idx.index(cid)]))
    left_ids = sorted(prev_active_set - active_set)

    # Active unit directions + keep unsculpted base-shell anchors that aren't too close to an active concept
    u_act = u_dirs_all[active_local] if len(active_local) > 0 else np.zeros((0, 3))
    keep_ico = []
    for iv in ico_v:
        if len(u_act) == 0 or float((u_act @ iv).max()) < 0.94:
            keep_ico.append(iv)
    # Guarantee origin is strictly inside hull by keeping at least 4 well-spaced ico anchors if sparse
    if len(u_act) + len(keep_ico) < 6:
        keep_ico = list(ico_v)
    ico_arr = np.array(keep_ico, dtype=np.float64).reshape(-1, 3)

    # Combine [active concept vertices | unsculpted shell anchors]
    U_comb = np.vstack([u_act, ico_arr]) if len(u_act) > 0 else ico_arr
    # Tiny deterministic jitter (1e-5) prevents exact coplanar degeneracy in Qhull
    rng = np.random.default_rng(1337 + len(U_comb))
    U_jit = U_comb + rng.normal(0.0, 1e-5, size=U_comb.shape)
    U_jit /= np.linalg.norm(U_jit, axis=1, keepdims=True)

    hull = ConvexHull(U_jit)
    # Orient every spherical Delaunay triangle strictly outward from origin
    tris = []
    for sim in hull.simplices:
        a, b, c = int(sim[0]), int(sim[1]), int(sim[2])
        va, vb, vc = U_comb[a], U_comb[b], U_comb[c]
        if float(np.dot(np.cross(vb - va, vc - va), va + vb + vc)) < 0:
            tris.append([a, c, b])
        else:
            tris.append([a, b, c])

    n_act = len(active_local)
    # Compute TWO physically exact radial mappings for every vertex:
    #   Mode A ("spires" - Outward Sculpture):
    #     Base shell at r=0.45; active concept grows OUTWARD smoothly from 0.45 -> 1.18 as margin rises above delta!
    #   Mode B ("capture" - Metric Shell Capture):
    #     Outer horizon shell at r=1.05; active concept pulls INWARD from 1.05 -> 0.25 as margin rises above delta!
    r_spires = np.full(len(U_comb), 0.45, dtype=np.float64)
    r_capture = np.full(len(U_comb), 1.05, dtype=np.float64)
    v_meta = []
    v_rgb = np.zeros((len(U_comb), 3), dtype=np.float64)
    base_rgb = hex_to_rgb("#263349")

    for k, li in enumerate(active_local):
        cid = int(others_idx[li])
        excess = max(0.0, float(margin_all[li]) - delta)
        # Smooth saturation: excess=0 -> exact shell boundary (zero pop-in!), excess=0.30 -> peak spire/pocket!
        strength = min(1.0, excess / 0.30)
        r_spires[k] = 0.45 + 0.78 * (strength ** 0.85)
        r_capture[k] = 1.05 - 0.78 * (strength ** 0.85)
        cinfo = concepts[cid]
        col_hex = ART_COLORS[cinfo["art_idx"]]
        v_rgb[k] = hex_to_rgb(col_hex)
        v_meta.append({
            "cid": cid,
            "n": cinfo["name"],
            "a": cinfo["art_idx"],
            "t": cinfo["tier"],
            "d": cinfo["depth"],
            "cos": round(float(cos_all[li]), 3),
            "m": round(float(margin_all[li]), 3),
            "isNew": cid in joined_ids,
        })
    for k in range(n_act, len(U_comb)):
        v_rgb[k] = base_rgb
        v_meta.append(None)  # Unsculpted base shell vertex

    pts_spires = U_comb * r_spires[:, None]
    pts_capture = U_comb * r_capture[:, None]

    # Compute exact 3D geometric concavity & surface greebling metrics on the outward concave hull!
    tot_area = 0.0
    tot_vol = 0.0
    tri_cols = []
    concave_edges = 0
    edge_normals = {}

    for a, b, c in tris:
        pa, pb, pc = pts_spires[a], pts_spires[b], pts_spires[c]
        cr = np.cross(pb - pa, pc - pa)
        area = 0.5 * float(np.linalg.norm(cr))
        tot_area += area
        tot_vol += abs(float(np.dot(pa, np.cross(pb, pc)))) / 6.0
        n_hat = cr / max(np.linalg.norm(cr), 1e-9)
        # Blend vertex colors cleanly; weight concept vertices slightly stronger than dark shell anchors
        wa = 1.0 if a < n_act else 0.35
        wb = 1.0 if b < n_act else 0.35
        wc = 1.0 if c < n_act else 0.35
        rgb = (wa * v_rgb[a] + wb * v_rgb[b] + wc * v_rgb[c]) / (wa + wb + wc)
        tri_cols.append(rgb_to_hex(rgb))
        for u_e, v_e, opp in [(a, b, c), (b, c, a), (c, a, b)]:
            ek = (min(u_e, v_e), max(u_e, v_e))
            edge_normals.setdefault(ek, []).append((n_hat, pts_spires[opp], pts_spires[u_e]))

    # Count genuinely CONCAVE dihedral edges (where opposite vertex sits ABOVE the adjacent face plane!)
    tot_edges = 0
    for ek, info in edge_normals.items():
        if len(info) == 2:
            tot_edges += 1
            (n1, _, p_shared), (_, opp2, _) = info
            # If opp2 is on the outward side of plane 1 -> dihedral angle > 180 deg -> CONCAVE crease!
            if float(np.dot(n1, opp2 - p_shared)) > 1e-3:
                concave_edges += 1

    # Isoperimetric Greeble Index: (A^1.5) / (6*sqrt(pi)*V) - 1 (0 = sphere, rises sharply as ridges/concavities grow!)
    greeble = (tot_area ** 1.5) / max(6.0 * math.sqrt(math.pi) * tot_vol, 1e-9) - 1.0
    concave_pct = 100.0 * concave_edges / max(tot_edges, 1)

    # Also grab 40 nearest OUTSIDE "orbiting stars" just outside the shell so user sees concepts waiting to cross!
    outside_local = np.where(~active_mask)[0]
    outside_ord = outside_local[np.argsort(-margin_all[outside_local])[:45]]
    outer_stars = []
    for li in outside_ord:
        cid = int(others_idx[li])
        gap = max(0.0, delta - float(margin_all[li]))
        r_out = 1.16 + min(0.45, gap * 2.5)
        p_out = u_dirs_all[li] * r_out
        outer_stars.append([
            round(float(p_out[0]), 3), round(float(p_out[1]), 3), round(float(p_out[2]), 3),
            concepts[cid]["art_idx"], concepts[cid]["name"].split(":")[0][:26],
            round(float(margin_all[li]), 3), cid in left_ids,
        ])

    return {
        "nAct": n_act,
        "vertsSpires": np.round(pts_spires, 3).tolist(),
        "vertsCapture": np.round(pts_capture, 3).tolist(),
        "tris": tris,
        "tcols": tri_cols,
        "vmeta": v_meta[:n_act],  # Only store metadata for active concept vertices!
        "stars": outer_stars,
        "joined": [[concepts[cid]["name"].split(":")[0][:28], concepts[cid]["art_idx"]] for cid in joined_ids[:6]],
        "left": [[concepts[cid]["name"].split(":")[0][:28], concepts[cid]["art_idx"]] for cid in left_ids[:6]],
        "metrics": {
            "verts": n_act,
            "tris": len(tris),
            "greeble": round(greeble, 3),
            "concave_pct": round(concave_pct, 1),
            "joined_cnt": len(joined_ids),
            "left_cnt": len(left_ids),
        },
    }, active_set


def main():
    t0 = time.time()
    data = np.load(NPZ_MAIN)
    manifest = json.load(open(MANIFEST_MAIN))
    bank = json.load(open(CONCEPTS_PATH))
    concepts = bank["concepts"]
    catalog = manifest["catalog"]
    C = len(concepts)

    step_to_cat = {e["step"]: i for i, e in enumerate(catalog) if not e["is_twin"]}
    sel_cat = [step_to_cat[s] for s in FRAMES_STEPS]

    U_steps = [preprocess_unit(data["h_n4_mean"][i]) for i in sel_cat]
    X_steps = [U - U.mean(axis=0, keepdims=True) for U in U_steps]
    U_f, S_f, _ = np.linalg.svd(X_steps[-1], full_matrices=False)
    Z_f = U_f[:, :32] * S_f[:32]
    Z_steps = []
    for X in X_steps:
        Ut, St, _ = np.linalg.svd(X, full_matrices=False)
        Zt = Ut[:, :32] * St[:32]
        R, _ = orthogonal_procrustes(Zt, Z_f)
        Z_steps.append(Zt @ R)

    ico_v = unit_ico_verts()
    Z_final = Z_steps[-1]

    all_data = {}
    for fc_idx, fc_short in FOCAL_CONCEPTS:
        cos_fin = U_steps[-1] @ U_steps[-1][fc_idx]
        top60 = [j for j in np.argsort(-cos_fin) if j != fc_idx][:60]
        _, _, Vt_loc = np.linalg.svd(Z_final[top60] - Z_final[fc_idx], full_matrices=False)
        Q_c = Vt_loc[:3].T
        others_idx = [j for j in range(C) if j != fc_idx]

        # Precompute directions, cosines, margins for all 36 frames
        frame_raw = []
        for ti, st in enumerate(FRAMES_STEPS):
            U_t, Z_t = U_steps[ti], Z_steps[ti]
            cos_all = (U_t @ U_t[fc_idx])[others_idx]
            mean_c = float(cos_all.mean())
            margin_all = cos_all - mean_c
            dZ = (Z_t[others_idx] - Z_t[fc_idx]) @ Q_c
            u_dirs = dZ / np.maximum(np.linalg.norm(dZ, axis=1, keepdims=True), 1e-8)
            frame_raw.append((st, u_dirs, cos_all, margin_all))

        presets_out = {}
        for pkey, plbl, delta in SHELL_PRESETS:
            frames = []
            prev_set = set()
            for st, u_dirs, cos_all, margin_all in frame_raw:
                fr, prev_set = build_concave_hull_frame(
                    u_dirs, cos_all, margin_all, others_idx, concepts, delta, ico_v, prev_set
                )
                fr["step"] = st
                fr["stage"] = stage_for_step(st)
                frames.append(fr)
            presets_out[pkey] = frames
            if pkey == "balanced":
                f0, f1, fmid, flast = frames[0]["metrics"], frames[1]["metrics"], frames[17]["metrics"], frames[-1]["metrics"]
                print(
                    f"  [{fc_short:24s}] Balanced Δ>=0.22 | verts: 0->{f0['verts']:2d}, 1k->{f1['verts']:2d}, 28k->{fmid['verts']:2d}, 71k->{flast['verts']:2d} | "
                    f"greeble: {f1['greeble']:.3f}->{flast['greeble']:.3f} | concave edges: {f1['concave_pct']:.0f}%->{flast['concave_pct']:.0f}%"
                )

        all_data[str(fc_idx)] = {
            "idx": fc_idx,
            "short": fc_short,
            "full_name": concepts[fc_idx]["name"],
            "art": ART_SHORT[concepts[fc_idx]["art_idx"]],
            "art_idx": concepts[fc_idx]["art_idx"],
            "presets": presets_out,
        }

    payload = {
        "steps": FRAMES_STEPS,
        "arts": ART_SHORT,
        "artColors": ART_COLORS,
        "focalList": [{"id": str(i), "short": s} for i, s in FOCAL_CONCEPTS],
        "presets": [{"k": k, "l": l, "d": d} for k, l, d in SHELL_PRESETS],
        "concepts": all_data,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Braid Toroid-520M — Relational Concave Hull (Concepts Defined by Neighbors)</title>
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
  #wrap {{ flex: 1; position: relative; cursor: grab; background: radial-gradient(circle at 50% 46%, #121b30 0%, #060911 72%); }}
  #wrap:active {{ cursor: grabbing; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  #tip {{
    position: absolute; pointer-events: none; display: none;
    background: rgba(7, 11, 20, 0.96); border: 1px solid #38bdf8; border-radius: 8px;
    padding: 8px 11px; font-size: 11.5px; max-width: 290px; z-index: 25; box-shadow: 0 8px 24px rgba(0,0,0,0.65);
  }}
  #hud {{
    position: absolute; top: 14px; left: 16px; pointer-events: none;
    background: rgba(10, 16, 28, 0.82); border: 1px solid #25344e; border-radius: 8px; padding: 8px 12px; max-width: 400px;
  }}
  #hud .ht {{ font-size: 13px; font-weight: 700; color: #f8fafc; }}
  #hud .hd {{ font-size: 11px; color: #94a3b8; margin-top: 3px; line-height: 1.4; }}
  aside {{
    width: 330px; background: #0b111e; border-left: 1px solid #1e293b;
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
  .feed-item {{ font-size: 11px; padding: 3px 6px; border-radius: 4px; margin-bottom: 3px; display: flex; align-items: center; gap: 5px; }}
  .feed-join {{ background: rgba(16, 185, 129, 0.14); border-left: 3px solid #10b981; color: #d1fae5; }}
  .feed-left {{ background: rgba(244, 63, 94, 0.14); border-left: 3px solid #f43f5e; color: #ffe4e6; }}
  .chk {{ display: flex; align-items: center; gap: 6px; font-size: 11.5px; color: #cbd5e1; margin-bottom: 5px; cursor: pointer; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px; font-size: 10.5px; }}
  .leg {{ display: flex; align-items: center; gap: 4px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
  footer {{
    background: #0c1220; border-top: 1px solid #1e293b; padding: 10px 18px;
    display: flex; align-items: center; gap: 14px;
  }}
  #playBtn {{
    background: #38bdf8; color: #04101c; border: none; border-radius: 6px;
    padding: 7px 14px; font-weight: 700; font-size: 12px; cursor: pointer; min-width: 74px;
  }}
  #scrub {{ flex: 1; accent-color: #38bdf8; cursor: pointer; }}
  #stepTxt {{ font-variant-numeric: tabular-nums; font-size: 13px; font-weight: 700; min-width: 220px; text-align: right; color: #f8fafc; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Relational Concave Hull — A Concept Defined by Its Neighbor Vertices</h1>
    <div class="sub">Dynamic Spherical-Delaunay Concave Polyhedron · Vertices Enter &amp; Exit as Relationships Form (Step 0 → 71,000)</div>
  </div>
  <div class="pills">
    <button class="pill active" data-rad="spires">Mode: Affinity Spires (Outward)</button>
    <button class="pill" data-rad="capture">Mode: Metric Shell Capture (Inward)</button>
    <span style="width:6px"></span>
    <button class="pill" data-preset="tight">Tight (Δ≥0.28)</button>
    <button class="pill active" data-preset="balanced">Balanced (Δ≥0.22)</button>
    <button class="pill" data-preset="wide">Wide (Δ≥0.16)</button>
  </div>
</header>

<main>
  <div id="wrap">
    <canvas id="cv"></canvas>
    <div id="hud">
      <div class="ht" id="hudTitle">—</div>
      <div class="hd" id="hudDesc">Every colored vertex on the hull is a real neighbor concept that crossed the relational shell threshold. Hover any vertex to inspect the relationship; watch concepts enter (+) and detach (−) across training!</div>
    </div>
    <div id="tip"></div>
  </div>
  <aside>
    <div class="card">
      <h3>Focal Concept (Origin Core)</h3>
      <select id="cSel"></select>
      <div id="stageLbl" style="font-size:12px;font-weight:700;color:#38bdf8;margin-top:8px;">—</div>
    </div>
    <div class="card">
      <h3>Dynamic Topology Metrics</h3>
      <div class="grid2" id="stats"></div>
    </div>
    <div class="card">
      <h3>Live Vertex Churn (+ Entered / − Detached)</h3>
      <div id="churnFeed" style="max-height:175px;overflow-y:auto;"></div>
    </div>
    <div class="card">
      <h3>Visual Controls</h3>
      <label class="chk"><input type="checkbox" id="chkWire" checked> Concave Triangulation Wireframe</label>
      <label class="chk"><input type="checkbox" id="chkNodes" checked> Highlight Concept Vertices (Flash +New)</label>
      <label class="chk"><input type="checkbox" id="chkStars" checked> Orbiting Concepts Outside Shell</label>
      <label class="chk"><input type="checkbox" id="chkGlass" checked> Translucent Shell Horizon Ring</label>
      <label class="chk"><input type="checkbox" id="chkLabels" checked> Top Neighbor Vertex Labels</label>
      <label class="chk"><input type="checkbox" id="chkSpin" checked> Gentle Turntable Orbit</label>
    </div>
    <div class="card">
      <h3>Vertex Color (Neighbor Liberal Art)</h3>
      <div class="legend" id="legBox"></div>
    </div>
  </aside>
</main>

<footer>
  <button id="playBtn">▶ Play</button>
  <input id="scrub" type="range" min="0" max="35" value="35">
  <div id="stepTxt">Step 71,000</div>
</footer>

<script>
const D = {json.dumps(payload, separators=(",", ":"))};

let conceptKey = D.focalList[0].id;
let presetKey = "balanced";
let radMode = "spires"; // "spires" or "capture"
let frameIdx = D.steps.length - 1;
let playing = false;
let yaw = 0.65, pitch = 0.34, zoom = 1.02;
let dragging = false, lx = 0, ly = 0;
let hoverNodes = [];
let hoverIdx = -1;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const wrap = document.getElementById("wrap");
const scrub = document.getElementById("scrub");
const cSel = document.getElementById("cSel");
const tip = document.getElementById("tip");

D.focalList.forEach(f => {{
  const o = document.createElement("option"); o.value = f.id; o.textContent = f.short; cSel.appendChild(o);
}});
document.getElementById("legBox").innerHTML = D.arts.map((a, i) =>
  `<div class="leg"><span class="dot" style="background:${{D.artColors[i]}}"></span>${{a}}</div>`
).join("") + `<div class="leg"><span class="dot" style="background:#263349"></span>Unsculpted Shell</div>`;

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
function hex2rgb(h) {{ const n = parseInt(h.slice(1), 16); return [(n>>16)&255, (n>>8)&255, n&255]; }}

const L1 = norm([-0.55, 0.72, 0.65]);
const L2 = norm([0.75, -0.35, -0.45]);
const H1 = norm([-0.55, 0.72, 1.65]);

function shade(baseRGB, nView, alpha=0.93) {{
  const d1 = Math.max(0, dot(nView, L1));
  const d2 = Math.max(0, dot(nView, L2));
  const spec = Math.pow(Math.max(0, dot(nView, H1)), 26) * 80;
  const r = Math.min(255, baseRGB[0]*(0.22 + 0.80*d1) + 28*d2 + spec);
  const g = Math.min(255, baseRGB[1]*(0.24 + 0.78*d1) + 52*d2 + spec);
  const b = Math.min(255, baseRGB[2]*(0.30 + 0.76*d1) + 92*d2 + spec);
  return `rgba(${{r|0}},${{g|0}},${{b|0}},${{alpha}})`;
}}

function rot(p) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = p[0]*cy - p[2]*sy, z1 = p[0]*sy + p[2]*cy;
  return [x1, p[1]*cp - z1*sp, p[1]*sp + z1*cp];
}}
function proj(pv, W, H) {{
  const persp = 4.2 / (4.2 - pv[2]);
  const sc = Math.min(W, H) * 0.31 * zoom * persp;
  return [W*0.5 + pv[0]*sc, H*0.5 - pv[1]*sc, pv[2], persp];
}}

function curFrame() {{ return D.concepts[conceptKey].presets[presetKey][frameIdx]; }}

function updateUI() {{
  const cObj = D.concepts[conceptKey];
  const f = curFrame();
  const m = f.metrics;
  document.getElementById("stepTxt").textContent = `Step ${{f.step.toLocaleString()}} (${{(f.step/800).toFixed(1)}}%)`;
  document.getElementById("stageLbl").textContent = f.stage;
  document.getElementById("hudTitle").textContent = `${{cObj.short}} — ${{m.verts}} Active Concept Vertices`;

  const sb = (k, v) => `<div class="stat"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`;
  document.getElementById("stats").innerHTML =
    sb("Active Vertices", `${{m.verts}} <span style="font-size:11px;color:#10b981">+${{m.joined_cnt}}</span> <span style="font-size:11px;color:#f43f5e">−${{m.left_cnt}}</span>`) +
    sb("Hull Triangles", m.tris) +
    sb("Greeble Index", m.greeble.toFixed(3)) +
    sb("Concave Edges", m.concave_pct.toFixed(0) + "%");

  let feed = "";
  f.joined.forEach(([nm, ai]) => {{
    feed += `<div class="feed-item feed-join"><span class="dot" style="background:${{D.artColors[ai]}}"></span><span><b>+</b> ${{nm}}</span></div>`;
  }});
  f.left.forEach(([nm, ai]) => {{
    feed += `<div class="feed-item feed-left"><span class="dot" style="background:${{D.artColors[ai]}}"></span><span><b>−</b> ${{nm}}</span></div>`;
  }});
  if (!feed) feed = `<div style="font-size:11px;color:#64748b;padding:4px 0">Stable hull topology at this step (0 vertices crossed shell)</div>`;
  document.getElementById("churnFeed").innerHTML = feed;
}}

document.querySelectorAll("[data-rad]").forEach(b => b.onclick = () => {{
  document.querySelectorAll("[data-rad]").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); radMode = b.dataset.rad;
}});
document.querySelectorAll("[data-preset]").forEach(b => b.onclick = () => {{
  document.querySelectorAll("[data-preset]").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); presetKey = b.dataset.preset; updateUI();
}});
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
    yaw += (e.clientX - lx) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY;
  }}
  const rect = cv.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = -1, bestD = 196;
  for (let i = 0; i < hoverNodes.length; i++) {{
    const dx = hoverNodes[i].sx - mx, dy = hoverNodes[i].sy - my;
    const d2 = dx*dx + dy*dy;
    if (d2 < bestD) {{ bestD = d2; best = i; }}
  }}
  hoverIdx = best;
  if (best >= 0) {{
    const nd = hoverNodes[best];
    tip.style.display = "block";
    tip.style.left = Math.min(rect.width - 295, mx + 14) + "px";
    tip.style.top = Math.max(8, my - 12) + "px";
    if (nd.kind === "vertex") {{
      const vm = nd.meta;
      tip.innerHTML = `<div style="font-weight:700;color:#f8fafc">${{vm.n}}</div>` +
        `<div style="color:${{D.artColors[vm.a]}};font-weight:600;margin-top:2px">${{D.arts[vm.a]}} · ${{vm.t}} · DAG depth ${{vm.d}}</div>` +
        `<div style="color:#94a3b8;margin-top:3px">cos = ${{vm.cos}} · excess margin Δ = +${{vm.m}}${{vm.isNew ? ' · <span style="color:#10b981;font-weight:700">NEW VERTEX!</span>' : ''}}</div>`;
    }} else {{
      tip.innerHTML = `<div style="font-weight:700;color:#cbd5e1">${{nd.name}} (Outside Shell)</div>` +
        `<div style="color:${{D.artColors[nd.a]}}">Excess margin Δ = +${{nd.m}}${{nd.justLeft ? ' · <span style="color:#f43f5e;font-weight:700">JUST DETACHED</span>' : ''}}</div>`;
    }}
  }} else {{
    tip.style.display = "none";
  }}
}};
wrap.onwheel = e => {{
  e.preventDefault();
  zoom = Math.max(0.5, Math.min(2.6, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
}};

let lastTick = 0;
function draw(ts) {{
  if (document.getElementById("chkSpin").checked && !dragging) yaw += 0.005;
  if (playing && ts - lastTick > 190) {{
    lastTick = ts;
    const mx = parseInt(scrub.max);
    if (frameIdx < mx) {{ frameIdx++; scrub.value = frameIdx; updateUI(); }}
    else {{ playing = false; document.getElementById("playBtn").textContent = "▶ Play"; }}
  }}

  const W = wrap.clientWidth, H = wrap.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const f = curFrame();
  const vRaw = radMode === "spires" ? f.vertsSpires : f.vertsCapture;
  const rV = vRaw.map(rot);
  const pV = rV.map(v => proj(v, W, H));
  const wire = document.getElementById("chkWire").checked;

  // Translucent horizon shell ring (shows the exact radius boundary where concepts enter/exit!)
  if (document.getElementById("chkGlass").checked) {{
    const shellR = radMode === "spires" ? 0.45 : 1.05;
    const sc = Math.min(W, H) * 0.31 * zoom * shellR;
    ctx.strokeStyle = radMode === "spires" ? "rgba(56,189,248,0.22)" : "rgba(56,189,248,0.32)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath(); ctx.arc(W*0.5, H*0.5, sc, 0, Math.PI*2); ctx.stroke();
    ctx.setLineDash([]);
  }}

  hoverNodes = [];

  // Orbiting concepts just outside the shell (waiting to enter / recently detached)
  if (document.getElementById("chkStars").checked) {{
    for (const st of f.stars) {{
      const rv = rot([st[0], st[1], st[2]]);
      const pv = proj(rv, W, H);
      const justLeft = st[6];
      ctx.fillStyle = justLeft ? "#f43f5e" : D.artColors[st[3]];
      ctx.globalAlpha = justLeft ? 0.95 : (rv[2] > 0 ? 0.48 : 0.22);
      ctx.beginPath(); ctx.arc(pv[0], pv[1], justLeft ? 4.2 : 2.3, 0, Math.PI*2); ctx.fill();
      ctx.globalAlpha = 1.0;
      hoverNodes.push({{ kind: "star", sx: pv[0], sy: pv[1], a: st[3], name: st[4], m: st[5], justLeft }});
    }}
  }}

  // Render lit concave hull triangles (painter's sorted)
  const tris = [];
  for (let i = 0; i < f.tris.length; i++) {{
    const [a, b, c] = f.tris[i];
    const va = rV[a], vb = rV[b], vc = rV[c];
    const n = norm(cross(sub(vb, va), sub(vc, va)));
    const cz = (va[2] + vb[2] + vc[2]) / 3.0;
    if (radMode === "spires" && n[2] < -0.18) continue;
    // In capture mode allow mild translucency so concave pockets read clearly!
    tris.push({{ z: cz, n, pa: pV[a], pb: pV[b], pc: pV[c], col: f.tcols[i] }});
  }}
  tris.sort((a, b) => a.z - b.z);

  const surfAlpha = radMode === "capture" ? 0.84 : 0.95;
  for (const t of tris) {{
    ctx.beginPath();
    ctx.moveTo(t.pa[0], t.pa[1]); ctx.lineTo(t.pb[0], t.pb[1]); ctx.lineTo(t.pc[0], t.pc[1]);
    ctx.closePath();
    ctx.fillStyle = shade(hex2rgb(t.col), t.n, surfAlpha);
    ctx.fill();
    if (wire) {{
      ctx.strokeStyle = "rgba(255,255,255,0.20)";
      ctx.lineWidth = 0.7;
      ctx.stroke();
    }}
  }}

  // Highlight active concept vertices directly on the hull!
  const showNodes = document.getElementById("chkNodes").checked;
  const frontLabels = [];
  for (let k = 0; k < f.nAct; k++) {{
    const rv = rV[k], pv = pV[k], vm = f.vmeta[k];
    if (rv[2] < -0.15) continue;
    hoverNodes.push({{ kind: "vertex", sx: pv[0], sy: pv[1], meta: vm }});
    if (showNodes) {{
      const isNew = vm.isNew;
      const rad = isNew ? 5.6 : 3.5;
      ctx.fillStyle = isNew ? "#10b981" : D.artColors[vm.a];
      ctx.beginPath(); ctx.arc(pv[0], pv[1], rad, 0, Math.PI*2); ctx.fill();
      ctx.strokeStyle = isNew ? "#ffffff" : "rgba(255,255,255,0.65)";
      ctx.lineWidth = isNew ? 1.8 : 0.9;
      ctx.stroke();
    }}
    if (rv[2] > 0.25) frontLabels.push({{ m: vm.m, sx: pv[0], sy: pv[1], n: vm.n, col: D.artColors[vm.a], isNew: vm.isNew }});
  }}

  // Focal concept origin glowing core
  const o = proj([0,0,0], W, H);
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.beginPath(); ctx.arc(o[0], o[1], 3.8, 0, Math.PI*2); ctx.fill();

  // Label top 7 strongest front-facing concept vertices!
  if (document.getElementById("chkLabels").checked) {{
    frontLabels.sort((a, b) => (b.isNew ? 0.12 : 0) + b.m - ((a.isNew ? 0.12 : 0) + a.m));
    ctx.font = "600 10px Inter, sans-serif";
    for (const fl of frontLabels.slice(0, 7)) {{
      const lbl = (fl.isNew ? "+ " : "") + fl.n.split(":")[0].slice(0, 24);
      const tw = ctx.measureText(lbl).width;
      ctx.fillStyle = "rgba(6,9,17,0.82)";
      ctx.fillRect(fl.sx + 7, fl.sy - 8, tw + 8, 14);
      ctx.strokeStyle = fl.isNew ? "#10b981" : fl.col; ctx.lineWidth = 0.9;
      ctx.strokeRect(fl.sx + 7, fl.sy - 8, tw + 8, 14);
      ctx.fillStyle = fl.isNew ? "#a7f3d0" : "#f8fafc";
      ctx.fillText(lbl, fl.sx + 11, fl.sy + 2.5);
    }}
  }}

  requestAnimationFrame(draw);
}}

updateUI();
requestAnimationFrame(draw);
</script>
</body>
</html>
"""
    out_html = os.path.join(ARTIFACT_DIR, "relational_concave_hull.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nSAVED Relational Concave Hull Studio -> {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
