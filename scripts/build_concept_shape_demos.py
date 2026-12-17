#!/usr/bin/env python3
"""
Build the 3-Tab Interactive Lit 3D Concept-Shape Demo Studio (`concept_greebling_trio_demo.html`):
  Tab 1 — Voronoi "Chisel-Gem": Exact 3D HalfspaceIntersection polytope around 1 focal concept,
          bounded & faceted by real neighbor concepts from Toroid-520M (Step 0 -> 71,000).
  Tab 2 — Multi-Context "Concept Body": Exact Marching Tetrahedra 3D iso-surface around 120
          real contextual realizations of WAVE and ENERGY (6 domains x 20 contexts, 16 milestones).
  Tab 3 — Relational "Terrain Shell": 642-vertex (1,280-triangle) geodesic sphere deformed by
          the live neighborhood affinity field + real Spherical Harmonic spectrum (l = 1..8).
"""
import json, math, os, time
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import HalfspaceIntersection
from scipy.special import lpmv

ANALYSIS_DIR = "/run/media/m/Akashic/ML/Braid/analysis"
NPZ_MAIN = os.path.join(ANALYSIS_DIR, "toroid_500m_trajectories.npz")
MANIFEST_MAIN = os.path.join(ANALYSIS_DIR, "manifest.json")
CONCEPTS_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"
NPZ_MC = os.path.join(ANALYSIS_DIR, "multicontext_wave_energy.npz")
META_MC = os.path.join(ANALYSIS_DIR, "multicontext_wave_energy_meta.json")
ARTIFACT_DIR = "/home/m/.gemini/antigravity/brain/58ac4c98-0249-4324-9f82-b8f493b0973b"

ART_SHORT = ["Grammar", "Logic", "Rhetoric", "Arithmetic", "Geometry", "Harmonics", "Cosmology"]
ART_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#fb923c", "#f87171"]

FOCAL_CONCEPTS = [
    (304, "Newtonian Gravitation"),
    (263, "Fourier Transforms"),
    (228, "Quantum Mechanics"),
    (73,  "Boolean Logic Gates"),
    (269, "Transformers & Attention"),
]

SAMPLE_STEPS = [
    0, 1000, 2000, 3000, 4000, 6000, 8000, 10000, 13000, 16000, 20000, 24000,
    28000, 32000, 36000, 40000, 44000, 48000, 52000, 56000, 60000, 64000, 68000, 71000,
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


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float64)


def rgb_to_hex(rgb):
    r, g, b = [int(max(0, min(255, round(x)))) for x in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def preprocess_unit(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


# ── ENGINE 1: Exact 3D Voronoi Chisel-Gem via HalfspaceIntersection ─────────

def make_bounding_dodecahedron(radius: float = 1.25):
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    raw = [
        (0, 1, phi), (0, -1, phi), (0, 1, -phi), (0, -1, -phi),
        (1, phi, 0), (-1, phi, 0), (1, -phi, 0), (-1, -phi, 0),
        (phi, 0, 1), (-phi, 0, 1), (phi, 0, -1), (-phi, 0, -1),
    ]
    normals = np.array(raw, dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return np.hstack([normals, np.full((len(normals), 1), -radius)])


def build_voronoi_gem_frame(normals_3d, dists, neighbor_meta, bound_hs):
    """Intersect exact 3D half-spaces around origin -> watertight labeled faceted gem."""
    hs_concepts = np.hstack([normals_3d, -dists[:, None]])
    hs_all = np.vstack([hs_concepts, bound_hs])
    n_c = len(dists)

    hsi = HalfspaceIntersection(hs_all, np.zeros(3, dtype=np.float64))
    verts = hsi.intersections  # [V, 3]
    if len(verts) < 4:
        return None

    # Identify active half-space faces: vertices where n . v - d ~ 0
    res = np.abs(verts @ hs_all[:, :3].T + hs_all[:, 3][None, :])  # [V, H]
    faces = []
    concept_facets = 0
    total_area = 0.0
    total_vol = 0.0
    carvers = []

    for hi in range(len(hs_all)):
        v_ids = np.where(res[:, hi] < 1e-5)[0]
        if len(v_ids) < 3:
            continue
        pts = verts[v_ids]
        center = pts.mean(axis=0)
        n = hs_all[hi, :3]
        # Build orthonormal tangent frame (e1, e2) in the face plane
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(n, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        rel = pts - center
        angles = np.arctan2(rel @ e2, rel @ e1)
        order = np.argsort(angles)
        v_sorted = v_ids[order].tolist()

        # Fan triangulate for area & signed volume wrt origin
        p0 = verts[v_sorted[0]]
        f_area = 0.0
        for k in range(1, len(v_sorted) - 1):
            p1, p2 = verts[v_sorted[k]], verts[v_sorted[k + 1]]
            cr = np.cross(p1 - p0, p2 - p0)
            a_tri = 0.5 * float(np.linalg.norm(cr))
            f_area += a_tri
            total_vol += abs(float(np.dot(p0, np.cross(p1, p2)))) / 6.0
        if f_area < 1e-5:
            continue
        total_area += f_area

        if hi < n_c:
            concept_facets += 1
            meta = neighbor_meta[hi]
            carvers.append((float(dists[hi]), float(f_area), meta["name"], meta["art"], float(meta["cos"])))
            faces.append({
                "v": v_sorted,
                "c": meta["color"],
                "lbl": meta["name"],
                "art": meta["art"],
                "cos": round(float(meta["cos"]), 3),
                "d": round(float(dists[hi]), 3),
                "area": round(f_area, 4),
            })
        else:
            faces.append({
                "v": v_sorted,
                "c": "#334155",
                "lbl": "Open Semantic Horizon",
                "art": "Horizon",
                "cos": 0.0,
                "d": round(float(-hs_all[hi, 3]), 3),
                "area": round(f_area, 4),
            })

    # Isoperimetric Greeble / Asphericity Index: (A^1.5) / (6*sqrt(pi)*V) - 1 (>= 0; 0=sphere)
    iso_ratio = (total_area ** 1.5) / max(6.0 * math.sqrt(math.pi) * total_vol, 1e-9) - 1.0
    carvers.sort(key=lambda x: -x[1])  # biggest carving faces first
    return {
        "verts": np.round(verts, 4).tolist(),
        "faces": faces,
        "metrics": {
            "facets": len(faces),
            "concept_facets": concept_facets,
            "area": round(total_area, 3),
            "vol": round(total_vol, 3),
            "asphericity": round(iso_ratio, 3),
            "top_carvers": [[n[:30], a, round(cs, 3)] for _, _, n, a, cs in carvers[:5]],
        },
    }


def build_demo1_voronoi(U_steps, Z_steps, concepts, steps):
    print("\n=== BUILDING DEMO 1: VORONOI CHISEL-GEM ===")
    bound_hs = make_bounding_dodecahedron(radius=1.18)
    C = len(concepts)
    Z_final = Z_steps[-1]  # [C, 32]
    out = {}

    for fc_idx, fc_short in FOCAL_CONCEPTS:
        # Local 3D tangent frame Q_c fixed from Step 71k closest 60 neighbors
        cos_fin = U_steps[-1] @ U_steps[-1][fc_idx]
        nbr_order = np.argsort(-cos_fin)
        top60 = [j for j in nbr_order if j != fc_idx][:60]
        diff_fin = Z_final[top60] - Z_final[fc_idx]
        _, _, Vt_loc = np.linalg.svd(diff_fin, full_matrices=False)
        Q_c = Vt_loc[:3].T  # [32, 3]

        frames = []
        for ti, st in enumerate(steps):
            U_t = U_steps[ti]
            Z_t = Z_steps[ti]
            cos_t = U_t @ U_t[fc_idx]
            # Project all 317 other concepts into local 3D frame Q_c
            others = [j for j in range(C) if j != fc_idx]
            dZ = (Z_t[others] - Z_t[fc_idx]) @ Q_c  # [317, 3]
            nrm = np.linalg.norm(dZ, axis=1, keepdims=True)
            normals = dZ / np.maximum(nrm, 1e-8)
            # True 2048-D chord half-distance: d_j = sqrt(1 - cos_j) in [0, sqrt(2)]
            # Scale cleanly so closest neighbors sit around r ~ 0.45..0.95
            dists = np.sqrt(np.clip(1.0 - cos_t[others], 0.01, 1.99))
            meta = [
                {
                    "name": concepts[j]["name"],
                    "art": ART_SHORT[concepts[j]["art_idx"]],
                    "color": ART_COLORS[concepts[j]["art_idx"]],
                    "cos": float(cos_t[j]),
                }
                for j in others
            ]
            gem = build_voronoi_gem_frame(normals, dists, meta, bound_hs)
            gem["step"] = st
            gem["stage"] = stage_for_step(st)
            frames.append(gem)

        f0, f1, fmid, flast = frames[0]["metrics"], frames[1]["metrics"], frames[len(frames)//2]["metrics"], frames[-1]["metrics"]
        print(
            f"  [{fc_short:24s}] concept facets: step0={f0['concept_facets']:2d} -> 1k={f1['concept_facets']:2d} "
            f"-> mid={fmid['concept_facets']:2d} -> 71k={flast['concept_facets']:2d} | vol: {f1['vol']:.2f}->{flast['vol']:.2f} | "
            f"top carver @71k: {flast['top_carvers'][0][0] if flast['top_carvers'] else '-'}"
        )
        out[str(fc_idx)] = {
            "idx": fc_idx,
            "short": fc_short,
            "full_name": concepts[fc_idx]["name"],
            "art": ART_SHORT[concepts[fc_idx]["art_idx"]],
            "frames": frames,
        }
    return out


# ── ENGINE 2: Pure-NumPy Vectorized Marching Tetrahedra (Multi-Context Body) ─

KUHN_TETS = np.array([
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
], dtype=np.int32)

CUBE_OFFSETS = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
], dtype=np.int32)


def marching_tetrahedra(grid_pts, field, grad_field, iso, domain_pts, domain_rgb, sigma_col=0.35):
    """
    Exact crack-free Kuhn Marching Tetrahedra on a [G, G, G] scalar field.
    Returns compact deduplicated vertices, oriented triangles, per-tri colors, area & volume.
    """
    G = field.shape[0]
    # Build all (G-1)^3 * 6 tetrahedra vertex indices into flattened G^3 grid
    ix, iy, iz = np.meshgrid(np.arange(G - 1), np.arange(G - 1), np.arange(G - 1), indexing="ij")
    base = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)  # [N_cubes, 3]
    corners = base[:, None, :] + CUBE_OFFSETS[None, :, :]  # [N_cubes, 8, 3]
    c_flat = corners[:, :, 0] * (G * G) + corners[:, :, 1] * G + corners[:, :, 2]  # [N_cubes, 8]
    tets = c_flat[:, KUHN_TETS].reshape(-1, 4)  # [N_tets, 4]

    f_flat = field.ravel()
    pts_flat = grid_pts.reshape(-1, 3)
    g_flat = grad_field.reshape(-1, 3)

    fv = f_flat[tets]  # [N_tets, 4]
    inside = fv >= iso
    cnt = inside.sum(axis=1)
    active = (cnt > 0) & (cnt < 4)
    if not np.any(active):
        return [], [], [], 0.0, 0.0

    tets_a = tets[active]
    fv_a = fv[active]
    in_a = inside[active]
    cnt_a = cnt[active]

    tri_p0, tri_p1, tri_p2 = [], [], []
    tri_gn = []

    def interp_edge(ia, ib, fa, fb):
        t = np.clip((iso - fa) / np.where(np.abs(fb - fa) > 1e-9, fb - fa, 1e-9), 0.0, 1.0)
        p = pts_flat[ia] + t[:, None] * (pts_flat[ib] - pts_flat[ia])
        g = g_flat[ia] + t[:, None] * (g_flat[ib] - g_flat[ia])
        return p, g

    # Case 1 (1 inside, 3 outside) & Case 3 (3 inside, 1 outside) -> 1 triangle each
    for target_cnt, pick_inside in [(1, True), (3, False)]:
        m = cnt_a == target_cnt
        if not np.any(m):
            continue
        tm, fm, inm = tets_a[m], fv_a[m], in_a[m]
        sel = inm if pick_inside else (~inm)
        # Sort columns so the lone vertex is col 0, the other 3 are cols 1,2,3
        ord_idx = np.argsort(~sel, axis=1)
        row = np.arange(len(tm))[:, None]
        ts = tm[row, ord_idx]
        fs = fm[row, ord_idx]
        p0, g0 = interp_edge(ts[:, 0], ts[:, 1], fs[:, 0], fs[:, 1])
        p1, g1 = interp_edge(ts[:, 0], ts[:, 2], fs[:, 0], fs[:, 2])
        p2, g2 = interp_edge(ts[:, 0], ts[:, 3], fs[:, 0], fs[:, 3])
        tri_p0.append(p0); tri_p1.append(p1); tri_p2.append(p2)
        tri_gn.append(-(g0 + g1 + g2))

    # Case 2 (2 inside, 2 outside) -> 2 triangles forming a quad
    m2 = cnt_a == 2
    if np.any(m2):
        tm, fm, inm = tets_a[m2], fv_a[m2], in_a[m2]
        ord_idx = np.argsort(~inm, axis=1)  # cols 0,1 inside; cols 2,3 outside
        row = np.arange(len(tm))[:, None]
        ts = tm[row, ord_idx]
        fs = fm[row, ord_idx]
        q0, g0 = interp_edge(ts[:, 0], ts[:, 2], fs[:, 0], fs[:, 2])
        q1, g1 = interp_edge(ts[:, 0], ts[:, 3], fs[:, 0], fs[:, 3])
        q2, g2 = interp_edge(ts[:, 1], ts[:, 3], fs[:, 1], fs[:, 3])
        q3, g3 = interp_edge(ts[:, 1], ts[:, 2], fs[:, 1], fs[:, 2])
        tri_p0.extend([q0, q0]); tri_p1.extend([q1, q2]); tri_p2.extend([q2, q3])
        tri_gn.extend([-(g0 + g1 + g2), -(g0 + g2 + g3)])

    P0 = np.vstack(tri_p0)
    P1 = np.vstack(tri_p1)
    P2 = np.vstack(tri_p2)
    GN = np.vstack(tri_gn)

    # Orient every triangle strictly outward using analytical gradient -grad(rho)
    cross = np.cross(P1 - P0, P2 - P0)
    flip = np.sum(cross * GN, axis=1) < 0
    P1_f = np.where(flip[:, None], P2, P1)
    P2_f = np.where(flip[:, None], P1, P2)
    cross = np.cross(P1_f - P0, P2_f - P0)

    areas = 0.5 * np.linalg.norm(cross, axis=1)
    keep = areas > 1e-6
    P0, P1_f, P2_f, areas = P0[keep], P1_f[keep], P2_f[keep], areas[keep]
    tot_area = float(areas.sum())
    # Signed volume via divergence theorem
    tot_vol = abs(float(np.sum(P0 * np.cross(P1_f, P2_f)) / 6.0))

    # Color every triangle by Gaussian-weighted RGB mix of the 120 context points!
    cent = (P0 + P1_f + P2_f) / 3.0  # [T, 3]
    diff = cent[:, None, :] - domain_pts[None, :, :]  # [T, 120, 3]
    d2 = np.sum(diff ** 2, axis=2)
    w = np.exp(-d2 / (2.0 * sigma_col * sigma_col))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
    tri_rgb = w @ domain_rgb  # [T, 3]
    tri_cols = [rgb_to_hex(c) for c in tri_rgb]

    # Deduplicate vertices to 3 decimals for super compact JSON
    all_v = np.vstack([P0, P1_f, P2_f])
    q_v = np.round(all_v, 3)
    uniq_v, inv = np.unique(q_v, axis=0, return_inverse=True)
    nT = len(P0)
    tris = np.stack([inv[:nT], inv[nT : 2 * nT], inv[2 * nT :]], axis=1).tolist()
    return uniq_v.tolist(), tris, tri_cols, tot_area, tot_vol


def build_demo2_multicontext():
    print("\n=== BUILDING DEMO 2: MULTI-CONTEXT CONCEPT BODIES (WAVE & ENERGY) ===")
    mc = np.load(NPZ_MC)
    meta = json.load(open(META_MC))
    steps = mc["steps"].tolist()

    # Fixed 22x22x22 grid over [-1.55, 1.55]^3 (fast, ~1,000-2,000 tris, super smooth!)
    G = 22
    lin = np.linspace(-1.55, 1.55, G)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    grid_pts = np.stack([gx, gy, gz], axis=-1)  # [G, G, G, 3]
    g_flat = grid_pts.reshape(-1, 3)

    out = {}
    for key, h_arr, nll_arr, doms, items in [
        ("wave",   mc["h_wave"], mc["nll_wave"], meta["wave_domains"],   meta["wave_items"]),
        ("energy", mc["h_ener"], mc["nll_ener"], meta["energy_domains"], meta["energy_items"]),
    ]:
        M, C, D = h_arr.shape
        dom_idx = np.array([it["domain_idx"] for it in items], dtype=np.int32)
        dom_rgb_tbl = np.array([hex_to_rgb(c) for _, c in doms])
        pt_rgb = dom_rgb_tbl[dom_idx]

        # Center unit-normalized contexts per checkpoint & align via O(16) Procrustes to Step 71k
        X_list = []
        for mi in range(M):
            U = preprocess_unit(h_arr[mi])
            X_list.append(U - U.mean(axis=0, keepdims=True))
        X_fin = X_list[-1]
        U_f, S_f, _ = np.linalg.svd(X_fin, full_matrices=False)
        Z_f = U_f[:, :16] * S_f[:16]
        # Fixed physical scale from Step 71k's 96th percentile 3D radius!
        p96 = float(np.percentile(np.linalg.norm(Z_f[:, :3], axis=1), 96)) + 1e-6

        coords3 = []
        for X in X_list:
            Ut, St, _ = np.linalg.svd(X, full_matrices=False)
            Zt = Ut[:, :16] * St[:16]
            R, _ = orthogonal_procrustes(Zt, Z_f)
            coords3.append(((Zt @ R)[:, :3]) / p96)

        # Calibrate Gaussian metaball width & iso threshold on Step 71k so lobes separate crisply
        sigma = 0.27
        d2_fin = np.sum((g_flat[:, None, :] - coords3[-1][None, :, :]) ** 2, axis=2)
        rho_fin = np.exp(-d2_fin / (2.0 * sigma * sigma)).sum(axis=1)
        iso = float(np.percentile(rho_fin[rho_fin > 0.5], 76))

        frames = []
        for mi, st in enumerate(steps):
            pts = coords3[mi]  # [120, 3]
            diff = g_flat[:, None, :] - pts[None, :, :]  # [G^3, 120, 3]
            d2 = np.sum(diff ** 2, axis=2)
            kern = np.exp(-d2 / (2.0 * sigma * sigma))  # [G^3, 120]
            rho = kern.sum(axis=1).reshape(G, G, G)
            # Analytical gradient grad(rho) = sum_i -(x - p_i)/sigma^2 * exp(...)
            grad = (-np.einsum("ni,nik->nk", kern, diff) / (sigma * sigma)).reshape(G, G, G, 3)

            verts, tris, tcols, area, vol = marching_tetrahedra(
                grid_pts, rho, grad, iso, pts, pt_rgb, sigma_col=0.34
            )
            greeble = (area ** 1.5) / max(6.0 * math.sqrt(math.pi) * vol, 1e-9) - 1.0 if vol > 1e-5 else 0.0

            # Domain separation metric (between-domain variance / within-domain variance in 3D + full 2048D)
            X_full = X_list[mi]
            cent_d = np.array([X_full[dom_idx == d].mean(axis=0) for d in range(6)])
            between = float(np.mean(np.sum(cent_d ** 2, axis=1)))
            within = float(np.mean([np.mean(np.sum((X_full[dom_idx == d] - cent_d[d]) ** 2, axis=1)) for d in range(6)]))
            fisher = between / max(within, 1e-9)

            # Mean radius of the 120 contexts (shows physical collapse -> budding expansion!)
            rad_mean = float(np.linalg.norm(pts, axis=1).mean())
            dom_cents = [np.round(pts[dom_idx == d].mean(axis=0), 3).tolist() for d in range(6)]

            frames.append({
                "step": st,
                "stage": stage_for_step(st),
                "verts": verts,
                "tris": tris,
                "tcols": tcols,
                "pts": np.round(pts, 3).tolist(),
                "dom_cents": dom_cents,
                "metrics": {
                    "tris": len(tris),
                    "area": round(area, 2),
                    "vol": round(vol, 2),
                    "greeble": round(greeble, 3),
                    "fisher": round(fisher, 3),
                    "radius": round(rad_mean, 3),
                    "ppl": round(math.exp(float(nll_arr[mi].mean())), 2),
                },
            })

        f1, fmid, flast = frames[1]["metrics"], frames[len(frames)//2]["metrics"], frames[-1]["metrics"]
        print(
            f"  [{key.upper():6s}] step 1k -> mid -> 71k | tris={f1['tris']}->{fmid['tris']}->{flast['tris']} | "
            f"greeble={f1['greeble']:.3f}->{fmid['greeble']:.3f}->{flast['greeble']:.3f} | "
            f"Fisher sep={f1['fisher']:.3f}->{fmid['fisher']:.3f}->{flast['fisher']:.3f} | radius={f1['radius']:.2f}->{flast['radius']:.2f}"
        )
        out[key] = {
            "name": key.upper(),
            "domains": [{"name": n, "color": c} for n, c in doms],
            "items": [{"d": it["domain_idx"], "t": it["text"]} for it in items],
            "frames": frames,
        }
    return out


# ── ENGINE 3: Relational Terrain Shell (642-Vert Icosphere + Real SH l=1..8) ─

def make_icosphere(subdiv: int = 3):
    """Regular icosahedron subdivided `subdiv` times -> subdiv=3 gives 642 verts, 1,280 tris."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    for _ in range(subdiv):
        mid_cache = {}
        new_faces = []
        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid_cache:
                v = verts[a] + verts[b]
                v /= np.linalg.norm(v)
                mid_cache[key] = len(verts)
                verts.append(v)
            return mid_cache[key]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        faces = new_faces
    # Ensure outward winding
    V = np.array(verts, dtype=np.float64)
    F = []
    for a, b, c in faces:
        cr = np.cross(V[b] - V[a], V[c] - V[a])
        if np.dot(cr, V[a] + V[b] + V[c]) < 0:
            F.append([a, c, b])
        else:
            F.append([a, b, c])
    return V, np.array(F, dtype=np.int32)


def real_sh_basis(V: np.ndarray, l_max: int = 8):
    """Real orthonormal spherical harmonics Y_lm evaluated on unit vectors V [N, 3]."""
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    phi = np.arctan2(y, x)
    cos_th = np.clip(z, -1.0, 1.0)
    cols = []
    ls = []
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            norm = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
            P = lpmv(am, l, cos_th)
            if m == 0:
                Y = norm * P
            elif m > 0:
                Y = math.sqrt(2.0) * norm * P * np.cos(am * phi)
            else:
                Y = math.sqrt(2.0) * norm * P * np.sin(am * phi)
            cols.append(Y)
            ls.append(l)
    B = np.column_stack(cols)  # [N, (l_max+1)^2]
    return B, np.array(ls, dtype=np.int32)


def build_demo3_terrain(U_steps, Z_steps, concepts, steps):
    print("\n=== BUILDING DEMO 3: RELATIONAL TERRAIN SHELL + SPHERICAL HARMONICS (l=1..8) ===")
    V_sph, F_sph = make_icosphere(subdiv=3)  # 642 verts, 1,280 tris
    B_sh, ls_sh = real_sh_basis(V_sph, l_max=8)
    B_pinv = np.linalg.pinv(B_sh)  # [(l+1)^2, 642]
    art_rgb = np.array([hex_to_rgb(c) for c in ART_COLORS])

    C = len(concepts)
    Z_final = Z_steps[-1]
    out = {
        "sphere_verts": np.round(V_sph, 4).tolist(),
        "sphere_tris": F_sph.tolist(),
        "concepts": {},
    }

    for fc_idx, fc_short in FOCAL_CONCEPTS:
        # Fix surrounding concept directions u_j on S^2 from Step 71k local 3D frame
        cos_fin = U_steps[-1] @ U_steps[-1][fc_idx]
        top60 = [j for j in np.argsort(-cos_fin) if j != fc_idx][:60]
        _, _, Vt_loc = np.linalg.svd(Z_final[top60] - Z_final[fc_idx], full_matrices=False)
        Q_c = Vt_loc[:3].T

        others = [j for j in range(C) if j != fc_idx]
        dZ_fin = (Z_final[others] - Z_final[fc_idx]) @ Q_c
        U_dir = dZ_fin / np.maximum(np.linalg.norm(dZ_fin, axis=1, keepdims=True), 1e-8)  # [317, 3]
        other_arts = np.array([concepts[j]["art_idx"] for j in others], dtype=np.int32)

        # von Mises-Fisher kernel weights on the 642 sphere vertices (kappa=10)
        dots = V_sph @ U_dir.T  # [642, 317]
        W_vmf = np.exp(10.0 * (dots - dots.max(axis=1, keepdims=True)))
        W_vmf /= W_vmf.sum(axis=1, keepdims=True)  # [642, 317]

        # Fixed dominant Art color per sphere vertex (from surrounding semantic directions)
        v_art_rgb = W_vmf @ art_rgb[other_arts]  # [642, 3]
        tri_art_cols = [rgb_to_hex(v_art_rgb[tri].mean(axis=0)) for tri in F_sph]

        # Top 8 closest neighbor pins at Step 71k to label the highest mountain ridges!
        top8_local = np.argsort(-cos_fin[others])[:8]
        pins = [
            {
                "dir": np.round(U_dir[li], 4).tolist(),
                "name": concepts[others[li]]["name"].split(":")[0][:26],
                "art": ART_SHORT[other_arts[li]],
                "color": ART_COLORS[other_arts[li]],
                "other_pos": int(li),
            }
            for li in top8_local
        ]

        frames = []
        for ti, st in enumerate(steps):
            cos_t = (U_steps[ti] @ U_steps[ti][fc_idx])[others]  # [317]
            field = W_vmf @ cos_t  # [642] in ~[0.05..0.85]
            # Fixed physical mapping: valleys carve inward as avgCos drops, ridges thrust out!
            radii = 0.36 + 0.92 * np.clip(field, 0.0, 1.0)
            # Spherical harmonic power spectrum P_l for l = 1..8 (exclude DC l=0)
            coeffs = B_pinv @ field
            p_l = [float(np.sum(coeffs[ls_sh == l] ** 2)) for l in range(1, 9)]
            tot_p = sum(p_l) + 1e-12
            roughness_hi = sum(p_l[3:]) / tot_p  # fraction of surface variance in l=4..8 greebles!
            relief = float(field.max() - field.min())
            pin_r = [round(float(0.36 + 0.92 * max(0.0, cos_t[p["other_pos"]])), 3) for p in pins]

            frames.append({
                "step": st,
                "stage": stage_for_step(st),
                "radii": np.round(radii, 3).tolist(),
                "field": np.round(field, 3).tolist(),
                "pin_r": pin_r,
                "sh_power": [round(x * 1e3, 3) for x in p_l],  # scaled x1000 for readable display
                "metrics": {
                    "relief": round(relief, 3),
                    "min_cos": round(float(field.min()), 3),
                    "max_cos": round(float(field.max()), 3),
                    "hi_freq_pct": round(100.0 * roughness_hi, 1),
                    "sh_total": round(tot_p * 1e3, 2),
                },
            })

        f1, flast = frames[1]["metrics"], frames[-1]["metrics"]
        print(
            f"  [{fc_short:24s}] relief: 1k={f1['relief']:.3f} -> 71k={flast['relief']:.3f} | "
            f"SH energy: {f1['sh_total']:.2f} -> {flast['sh_total']:.2f} | hi-freq (l>=4): {f1['hi_freq_pct']:.1f}% -> {flast['hi_freq_pct']:.1f}%"
        )
        out["concepts"][str(fc_idx)] = {
            "idx": fc_idx,
            "short": fc_short,
            "full_name": concepts[fc_idx]["name"],
            "art": ART_SHORT[concepts[fc_idx]["art_idx"]],
            "tri_art_cols": tri_art_cols,
            "pins": pins,
            "frames": frames,
        }
    return out


def write_studio_html(demo1, demo2, demo3, steps_main):
    payload = {
        "stepsMain": steps_main,
        "arts": ART_SHORT,
        "artColors": ART_COLORS,
        "focalList": [{"id": str(i), "short": s} for i, s in FOCAL_CONCEPTS],
        "demo1": demo1,
        "demo2": demo2,
        "demo3": demo3,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Braid Toroid-520M — 3D Concept Shape & Progressive Greebling Studio</title>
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
  .tabs {{ display: flex; gap: 6px; }}
  .tab {{
    background: #141e33; border: 1px solid #2b3c5a; color: #cbd5e1;
    padding: 7px 13px; border-radius: 7px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all .15s;
  }}
  .tab:hover {{ border-color: #38bdf8; color: #fff; }}
  .tab.active {{ background: linear-gradient(135deg, #0ea5e9, #6366f1); border-color: #38bdf8; color: #fff; box-shadow: 0 0 14px rgba(14,165,233,0.35); }}
  main {{ flex: 1; display: flex; position: relative; overflow: hidden; }}
  #stageWrap {{ flex: 1; position: relative; cursor: grab; background: radial-gradient(circle at 50% 45%, #11192c 0%, #060911 72%); }}
  #stageWrap:active {{ cursor: grabbing; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  #tip {{
    position: absolute; pointer-events: none; display: none;
    background: rgba(8, 12, 22, 0.95); border: 1px solid #38bdf8; border-radius: 8px;
    padding: 8px 11px; font-size: 11.5px; max-width: 280px; z-index: 25; box-shadow: 0 8px 24px rgba(0,0,0,0.65);
  }}
  #modeBadge {{
    position: absolute; top: 14px; left: 16px; pointer-events: none;
    background: rgba(11, 17, 30, 0.82); border: 1px solid #26354f; border-radius: 8px; padding: 8px 12px; max-width: 390px;
  }}
  #modeBadge .mt {{ font-size: 13px; font-weight: 700; color: #f8fafc; }}
  #modeBadge .md {{ font-size: 11px; color: #94a3b8; margin-top: 3px; line-height: 1.38; }}
  aside {{
    width: 320px; background: #0b111e; border-left: 1px solid #1e293b;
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
  .bar-row {{ display: flex; align-items: center; gap: 6px; margin-bottom: 4px; font-size: 11px; }}
  .bar-lbl {{ width: 78px; color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .bar-bg {{ flex: 1; height: 8px; background: #070b14; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.1s; }}
  .bar-val {{ width: 42px; text-align: right; color: #94a3b8; font-variant-numeric: tabular-nums; }}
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
    <h1>Braid Toroid-520M — Single-Concept 3D Shape & "Progressive Greebling" Studio</h1>
    <div class="sub">Three real-data lit 3D sculptural representations from Step 0 → 71,000 · Drag to orbit · Scroll to zoom</div>
  </div>
  <div class="tabs">
    <button class="tab active" data-tab="voronoi">1. Voronoi Chisel-Gem</button>
    <button class="tab" data-tab="body">2. Multi-Context Body (120×)</button>
    <button class="tab" data-tab="terrain">3. Relational Terrain Shell</button>
  </div>
</header>

<main>
  <div id="stageWrap">
    <canvas id="cv"></canvas>
    <div id="modeBadge"><div class="mt" id="bTitle"></div><div class="md" id="bDesc"></div></div>
    <div id="tip"></div>
  </div>
  <aside>
    <div class="card">
      <h3>Focal Concept</h3>
      <select id="conceptSel"></select>
      <div id="stageTag" style="font-size:12px;font-weight:700;color:#38bdf8;margin-top:8px;">—</div>
    </div>
    <div class="card">
      <h3>Live Sculptural Metrics</h3>
      <div class="grid2" id="statsGrid"></div>
    </div>
    <div class="card">
      <h3 id="detailTitle">Details</h3>
      <div id="detailBox"></div>
    </div>
    <div class="card">
      <h3>Render Options</h3>
      <label class="chk"><input type="checkbox" id="chkWire" checked> Facet / Mesh Wireframe Edges</label>
      <label class="chk"><input type="checkbox" id="chkLabels" checked> Concept / Domain Callouts</label>
      <label class="chk" id="xrayWrap"><input type="checkbox" id="chkXray"> X-Ray Internal Context Cloud (120 pts)</label>
      <label class="chk" id="reliefWrap"><input type="checkbox" id="chkRelief" checked> Color Terrain by Relief (Valleys→Peaks)</label>
      <label class="chk"><input type="checkbox" id="chkSpin" checked> Gentle Turntable Orbit</label>
    </div>
    <div class="card">
      <h3>Legend</h3>
      <div class="legend" id="legBox"></div>
    </div>
  </aside>
</main>

<footer>
  <button id="playBtn">▶ Play</button>
  <input id="scrub" type="range" min="0" max="23" value="23">
  <div id="stepTxt">Step 71,000</div>
</footer>

<script>
const D = {json.dumps(payload, separators=(",", ":"))};

let tab = "voronoi";
let conceptKey = D.focalList[0].id;
let frameIdx = 23;
let playing = false;
let yaw = 0.65, pitch = 0.36, zoom = 1.08;
let dragging = false, lx = 0, ly = 0;
let hoverPolys = []; // stored each frame for facet hover picking

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const wrap = document.getElementById("stageWrap");
const scrub = document.getElementById("scrub");
const sel = document.getElementById("conceptSel");
const tip = document.getElementById("tip");

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  cv.width = wrap.clientWidth * dpr;
  cv.height = wrap.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener("resize", resize);
resize();

// Vector helpers
const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const norm = a => {{ const l = Math.hypot(a[0], a[1], a[2]) || 1e-9; return [a[0]/l, a[1]/l, a[2]/l]; }};

function hex2rgb(h) {{
  const n = parseInt(h.slice(1), 16);
  return [(n>>16)&255, (n>>8)&255, n&255];
}}
function reliefColor(v) {{
  // Deep indigo valley (0.25) -> teal (0.50) -> warm gold (0.68) -> bright coral-white spire (0.82+)
  const t = Math.max(0, Math.min(1, (v - 0.25) / 0.56));
  let r, g, b;
  if (t < 0.35) {{
    const u = t / 0.35;
    r = 22 + u * 20; g = 34 + u * 115; b = 95 + u * 95;
  }} else if (t < 0.72) {{
    const u = (t - 0.35) / 0.37;
    r = 42 + u * 208; g = 149 + u * 55; b = 190 - u * 145;
  }} else {{
    const u = (t - 0.72) / 0.28;
    r = 250 + u * 5; g = 204 - u * 90 + u * 135; b = 45 + u * 190;
  }}
  return [r, g, b];
}}

// Lighting in view space (key light upper-left-front, cool rim light right-back)
const L1 = norm([-0.55, 0.72, 0.65]);
const L2 = norm([0.75, -0.35, -0.45]);
const H1 = norm([-0.55, 0.72, 1.65]); // Blinn-Phong half vector with view=(0,0,1)

function shadeRGB(baseRGB, nView, alpha=1.0) {{
  const d1 = Math.max(0, dot(nView, L1));
  const d2 = Math.max(0, dot(nView, L2));
  const spec = Math.pow(Math.max(0, dot(nView, H1)), 28) * 85;
  const r = Math.min(255, baseRGB[0] * (0.22 + 0.82 * d1) + 32 * d2 + spec);
  const g = Math.min(255, baseRGB[1] * (0.24 + 0.80 * d1) + 55 * d2 + spec);
  const b = Math.min(255, baseRGB[2] * (0.30 + 0.78 * d1) + 95 * d2 + spec);
  return `rgba(${{r|0}},${{g|0}},${{b|0}},${{alpha}})`;
}}

function rotPoint(p) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = p[0] * cy - p[2] * sy;
  const z1 = p[0] * sy + p[2] * cy;
  const y2 = p[1] * cp - z1 * sp;
  const z2 = p[1] * sp + z1 * cp;
  return [x1, y2, z2];
}}

function projView(pv, W, H, scaleMult=0.33) {{
  const persp = 4.2 / (4.2 - pv[2]);
  const sc = Math.min(W, H) * scaleMult * zoom * persp;
  return [W * 0.5 + pv[0] * sc, H * 0.5 - pv[1] * sc, pv[2], persp];
}}

function populateSelector() {{
  sel.innerHTML = "";
  if (tab === "body") {{
    [["wave", "WAVE (120 real contexts · 6 domains)"], ["energy", "ENERGY (120 real contexts · 6 domains)"]].forEach(([k, l]) => {{
      const o = document.createElement("option"); o.value = k; o.textContent = l; sel.appendChild(o);
    }});
    conceptKey = "wave";
  }} else {{
    D.focalList.forEach(f => {{
      const o = document.createElement("option"); o.value = f.id; o.textContent = f.short; sel.appendChild(o);
    }});
    conceptKey = D.focalList[0].id;
  }}
  sel.value = conceptKey;
}}

function setTab(newTab) {{
  tab = newTab;
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
  populateSelector();
  document.getElementById("xrayWrap").style.display = tab === "body" ? "flex" : "none";
  document.getElementById("reliefWrap").style.display = tab === "terrain" ? "flex" : "none";

  const frames = getFrames();
  scrub.max = frames.length - 1;
  frameIdx = frames.length - 1;
  scrub.value = frameIdx;

  if (tab === "voronoi") {{
    document.getElementById("bTitle").textContent = "1. Voronoi Chisel-Gem (Negative Sculpting)";
    document.getElementById("bDesc").textContent = "Exact 3D intersection of bisecting half-spaces from all 317 neighbor concepts at true 2048-D cosine distances. Hover any crystal face to see which rival concept carved it.";
    document.getElementById("detailTitle").textContent = "Largest Carving Neighbor Facets";
  }} else if (tab === "body") {{
    document.getElementById("bTitle").textContent = "2. Multi-Context Concept Body (120 Realizations)";
    document.getElementById("bDesc").textContent = "Exact 3D Marching Tetrahedra iso-surface around 120 real contextual sentences of one concept. Watch an undifferentiated clay lump bud into 6 articulated domain lobes.";
    document.getElementById("detailTitle").textContent = "Sub-Domain Anatomy (6 × 20 Contexts)";
  }} else {{
    document.getElementById("bTitle").textContent = "3. Relational Terrain Shell + Spherical Harmonics";
    document.getElementById("bDesc").textContent = "642-vertex Phong-lit sphere deformed by live semantic affinity around one concept. Valleys carve deep in unrelated directions while mountain ridges erupt toward prerequisite neighbors.";
    document.getElementById("detailTitle").textContent = "Spherical Harmonic Roughness Spectrum (ℓ = 1..8)";
  }}
  renderLegend();
  updateSidebar();
}}

function getFrames() {{
  if (tab === "voronoi") return D.demo1[conceptKey].frames;
  if (tab === "body") return D.demo2[conceptKey].frames;
  return D.demo3.concepts[conceptKey].frames;
}}

function statBox(k, v) {{
  return `<div class="stat"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`;
}}
function barRow(lbl, frac, col, txt) {{
  const p = Math.max(0, Math.min(100, frac * 100));
  return `<div class="bar-row"><div class="bar-lbl" title="${{lbl}}">${{lbl}}</div><div class="bar-bg"><div class="bar-fill" style="width:${{p.toFixed(1)}}%;background:${{col}}"></div></div><div class="bar-val">${{txt}}</div></div>`;
}}

function renderLegend() {{
  const box = document.getElementById("legBox");
  if (tab === "body") {{
    box.innerHTML = D.demo2[conceptKey].domains.map(d => `<div class="leg"><span class="dot" style="background:${{d.color}}"></span>${{d.name}}</div>`).join("");
  }} else {{
    box.innerHTML = D.arts.map((a, i) => `<div class="leg"><span class="dot" style="background:${{D.artColors[i]}}"></span>${{a}}</div>`).join("");
  }}
}}

function updateSidebar() {{
  const f = getFrames()[frameIdx];
  document.getElementById("stepTxt").textContent = `Step ${{f.step.toLocaleString()}} (${{(f.step/800).toFixed(1)}}%)`;
  document.getElementById("stageTag").textContent = f.stage;
  const sg = document.getElementById("statsGrid");
  const db = document.getElementById("detailBox");

  if (tab === "voronoi") {{
    const m = f.metrics;
    sg.innerHTML =
      statBox("Concept Facets", m.concept_facets) +
      statBox("Total Faces", m.facets) +
      statBox("Cell Volume", m.vol.toFixed(2)) +
      statBox("Asphericity", m.asphericity.toFixed(3));
    db.innerHTML = m.top_carvers.map(([nm, art, cs]) => {{
      const ai = D.arts.indexOf(art);
      const col = ai >= 0 ? D.artColors[ai] : "#94a3b8";
      return barRow(nm, cs, col, cs.toFixed(2));
    }}).join("");
  }} else if (tab === "body") {{
    const m = f.metrics;
    sg.innerHTML =
      statBox("Greeble Index", m.greeble.toFixed(3)) +
      statBox("Domain Fisher", m.fisher.toFixed(3)) +
      statBox("Surface Area", m.area.toFixed(1)) +
      statBox("Concept PPL", m.ppl.toFixed(1));
    const doms = D.demo2[conceptKey].domains;
    db.innerHTML = doms.map((d, i) => {{
      const c = f.dom_cents[i];
      const dist = Math.hypot(c[0], c[1], c[2]);
      return barRow(d.name, dist / 1.15, d.color, "r=" + dist.toFixed(2));
    }}).join("");
  }} else {{
    const m = f.metrics;
    sg.innerHTML =
      statBox("Relief (Max−Min)", m.relief.toFixed(3)) +
      statBox("SH Energy (×1e3)", m.sh_total.toFixed(1)) +
      statBox("Valley Min Cos", m.min_cos.toFixed(3)) +
      statBox("Peak Max Cos", m.max_cos.toFixed(3));
    const sh = f.sh_power;
    const mx = Math.max(...sh, 0.5);
    const cols = ["#38bdf8","#38bdf8","#a78bfa","#a78bfa","#fbbf24","#fbbf24","#f87171","#f87171"];
    db.innerHTML = sh.map((v, i) => barRow(`Harmonic ℓ=${{i+1}}`, v / mx, cols[i], v.toFixed(2))).join("");
  }}
}}

document.querySelectorAll(".tab").forEach(b => b.onclick = () => setTab(b.dataset.tab));
sel.onchange = () => {{ conceptKey = sel.value; renderLegend(); updateSidebar(); }};
scrub.oninput = () => {{ frameIdx = parseInt(scrub.value); updateSidebar(); }};
document.getElementById("playBtn").onclick = () => {{
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "⏸ Pause" : "▶ Play";
  if (playing && frameIdx >= parseInt(scrub.max)) {{ frameIdx = 0; scrub.value = 0; updateSidebar(); }}
}};

wrap.onmousedown = e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }};
window.onmouseup = () => {{ dragging = false; }};
window.onmousemove = e => {{
  if (dragging) {{
    yaw += (e.clientX - lx) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY;
  }}
  if (tab === "voronoi" && hoverPolys.length) {{
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    // Test front-most polygons first
    let hit = null;
    for (let i = hoverPolys.length - 1; i >= 0; i--) {{
      if (pointInPoly(mx, my, hoverPolys[i].pts)) {{ hit = hoverPolys[i]; break; }}
    }}
    if (hit) {{
      tip.style.display = "block";
      tip.style.left = Math.min(rect.width - 285, mx + 14) + "px";
      tip.style.top = Math.max(8, my - 12) + "px";
      tip.innerHTML = `<div style="font-weight:700;color:#f8fafc">Facet Carved By:</div>` +
        `<div style="color:${{hit.meta.c}};font-weight:700;margin-top:2px">${{hit.meta.lbl}}</div>` +
        `<div style="color:#94a3b8;margin-top:3px">${{hit.meta.art}} · cos = ${{hit.meta.cos}} · half-dist = ${{hit.meta.d}}</div>`;
    }} else {{
      tip.style.display = "none";
    }}
  }} else {{
    tip.style.display = "none";
  }}
}};
wrap.onwheel = e => {{
  e.preventDefault();
  zoom = Math.max(0.5, Math.min(2.6, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
}};

function pointInPoly(x, y, poly) {{
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {{
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi)) inside = !inside;
  }}
  return inside;
}}

function drawVoronoi(W, H) {{
  const f = D.demo1[conceptKey].frames[frameIdx];
  const rV = f.verts.map(rotPoint);
  const pV = rV.map(v => projView(v, W, H, 0.34));
  const wire = document.getElementById("chkWire").checked;
  const polys = [];

  for (const face of f.faces) {{
    const ids = face.v;
    const v0 = rV[ids[0]], v1 = rV[ids[1]], v2 = rV[ids[2]];
    let n = norm(cross(sub(v1, v0), sub(v2, v0)));
    // Ensure outward normal wrt rotated centroid (since origin is strictly inside!)
    let cx = 0, cy = 0, cz = 0;
    for (const id of ids) {{ cx += rV[id][0]; cy += rV[id][1]; cz += rV[id][2]; }}
    cx /= ids.length; cy /= ids.length; cz /= ids.length;
    if (n[0]*cx + n[1]*cy + n[2]*cz < 0) n = [-n[0], -n[1], -n[2]];
    if (n[2] < -0.15) continue; // back-face cull
    polys.push({{ z: cz, n, pts: ids.map(id => pV[id]), meta: face }});
  }}
  polys.sort((a, b) => a.z - b.z);
  hoverPolys = polys;

  for (const pl of polys) {{
    ctx.beginPath();
    pl.pts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
    ctx.closePath();
    ctx.fillStyle = shadeRGB(hex2rgb(pl.meta.c), pl.n, 0.94);
    ctx.fill();
    if (wire) {{
      ctx.strokeStyle = "rgba(255,255,255,0.28)";
      ctx.lineWidth = 0.9;
      ctx.stroke();
    }}
  }}

  // Focal concept glowing core marker at origin
  const o = projView([0,0,0], W, H, 0.34);
  ctx.fillStyle = "rgba(255,255,255,0.9)";
  ctx.beginPath(); ctx.arc(o[0], o[1], 3.5, 0, Math.PI*2); ctx.fill();

  if (document.getElementById("chkLabels").checked) {{
    // Label top 4 largest front-facing concept facets!
    const front = polys.filter(p => p.meta.art !== "Horizon" && p.n[2] > 0.45).sort((a,b) => b.meta.area - a.meta.area).slice(0, 5);
    ctx.font = "600 10px Inter, sans-serif";
    for (const pl of front) {{
      let sx = 0, sy = 0;
      pl.pts.forEach(p => {{ sx += p[0]; sy += p[1]; }});
      sx /= pl.pts.length; sy /= pl.pts.length;
      const lbl = pl.meta.lbl.split(":")[0].slice(0, 22);
      const tw = ctx.measureText(lbl).width;
      ctx.fillStyle = "rgba(6,9,17,0.78)";
      ctx.fillRect(sx - tw/2 - 4, sy - 8, tw + 8, 14);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(lbl, sx - tw/2, sy + 2.5);
    }}
  }}
}}

function drawBody(W, H) {{
  hoverPolys = [];
  const obj = D.demo2[conceptKey];
  const f = obj.frames[frameIdx];
  const rV = f.verts.map(rotPoint);
  const pV = rV.map(v => projView(v, W, H, 0.30));
  const wire = document.getElementById("chkWire").checked;
  const xray = document.getElementById("chkXray").checked;

  const tris = [];
  for (let i = 0; i < f.tris.length; i++) {{
    const [a, b, c] = f.tris[i];
    const va = rV[a], vb = rV[b], vc = rV[c];
    const n = norm(cross(sub(vb, va), sub(vc, va)));
    if (!xray && n[2] < -0.1) continue;
    const cz = (va[2] + vb[2] + vc[2]) / 3.0;
    tris.push({{ z: cz, n, pa: pV[a], pb: pV[b], pc: pV[c], col: f.tcols[i] }});
  }}
  tris.sort((a, b) => a.z - b.z);

  const surfAlpha = xray ? 0.38 : 0.96;
  for (const t of tris) {{
    ctx.beginPath();
    ctx.moveTo(t.pa[0], t.pa[1]); ctx.lineTo(t.pb[0], t.pb[1]); ctx.lineTo(t.pc[0], t.pc[1]);
    ctx.closePath();
    ctx.fillStyle = shadeRGB(hex2rgb(t.col), t.n, surfAlpha);
    ctx.fill();
    if (wire) {{
      ctx.strokeStyle = xray ? "rgba(255,255,255,0.10)" : "rgba(15,23,42,0.22)";
      ctx.lineWidth = 0.55;
      ctx.stroke();
    }}
  }}

  if (xray) {{
    // Draw the 120 embedded real contextual realizations inside the shell!
    for (let i = 0; i < f.pts.length; i++) {{
      const p = projView(rotPoint(f.pts[i]), W, H, 0.30);
      ctx.fillStyle = obj.domains[obj.items[i].d].color;
      ctx.beginPath(); ctx.arc(p[0], p[1], 3.0, 0, Math.PI*2); ctx.fill();
    }}
  }}

  if (document.getElementById("chkLabels").checked) {{
    ctx.font = "700 11px Inter, sans-serif";
    obj.domains.forEach((dom, di) => {{
      const c = f.dom_cents[di];
      // Push label slightly outward from centroid so it reads cleanly around the lobe
      const l = Math.hypot(c[0], c[1], c[2]) || 1;
      const lp = [c[0] * (1 + 0.35/l), c[1] * (1 + 0.35/l), c[2] * (1 + 0.35/l)];
      const p = projView(rotPoint(lp), W, H, 0.30);
      const tw = ctx.measureText(dom.name).width;
      ctx.fillStyle = "rgba(6,9,17,0.82)";
      ctx.fillRect(p[0] - tw/2 - 5, p[1] - 9, tw + 10, 16);
      ctx.strokeStyle = dom.color; ctx.lineWidth = 1;
      ctx.strokeRect(p[0] - tw/2 - 5, p[1] - 9, tw + 10, 16);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(dom.name, p[0] - tw/2, p[1] + 3);
    }});
  }}
}}

function drawTerrain(W, H) {{
  hoverPolys = [];
  const cObj = D.demo3.concepts[conceptKey];
  const f = cObj.frames[frameIdx];
  const baseV = D.demo3.sphere_verts;
  const trisIdx = D.demo3.sphere_tris;
  const wire = document.getElementById("chkWire").checked;
  const useRelief = document.getElementById("chkRelief").checked;

  const rV = baseV.map((v, i) => {{
    const r = f.radii[i];
    return rotPoint([v[0]*r, v[1]*r, v[2]*r]);
  }});
  const pV = rV.map(v => projView(v, W, H, 0.34));

  const tris = [];
  for (let i = 0; i < trisIdx.length; i++) {{
    const [a, b, c] = trisIdx[i];
    const va = rV[a], vb = rV[b], vc = rV[c];
    let n = norm(cross(sub(vb, va), sub(vc, va)));
    const cz = (va[2] + vb[2] + vc[2]) / 3.0;
    if (n[2] < -0.15) continue;
    const fMean = (f.field[a] + f.field[b] + f.field[c]) / 3.0;
    const rgb = useRelief ? reliefColor(fMean) : hex2rgb(cObj.tri_art_cols[i]);
    tris.push({{ z: cz, n, pa: pV[a], pb: pV[b], pc: pV[c], rgb }});
  }}
  tris.sort((a, b) => a.z - b.z);

  for (const t of tris) {{
    ctx.beginPath();
    ctx.moveTo(t.pa[0], t.pa[1]); ctx.lineTo(t.pb[0], t.pb[1]); ctx.lineTo(t.pc[0], t.pc[1]);
    ctx.closePath();
    ctx.fillStyle = shadeRGB(t.rgb, t.n, 0.97);
    ctx.fill();
    if (wire) {{
      ctx.strokeStyle = "rgba(15,23,42,0.22)";
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }}
  }}

  if (document.getElementById("chkLabels").checked) {{
    ctx.font = "600 10px Inter, sans-serif";
    cObj.pins.forEach((pin, pi) => {{
      const r0 = f.pin_r[pi];
      const v0 = rotPoint([pin.dir[0]*r0, pin.dir[1]*r0, pin.dir[2]*r0]);
      if (v0[2] < -0.1) return;
      const v1 = rotPoint([pin.dir[0]*(r0+0.20), pin.dir[1]*(r0+0.20), pin.dir[2]*(r0+0.20)]);
      const p0 = projView(v0, W, H, 0.34);
      const p1 = projView(v1, W, H, 0.34);
      ctx.strokeStyle = pin.color; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
      ctx.fillStyle = pin.color;
      ctx.beginPath(); ctx.arc(p0[0], p0[1], 3, 0, Math.PI*2); ctx.fill();
      const tw = ctx.measureText(pin.name).width;
      ctx.fillStyle = "rgba(6,9,17,0.82)";
      ctx.fillRect(p1[0] - tw/2 - 4, p1[1] - 8, tw + 8, 14);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(pin.name, p1[0] - tw/2, p1[1] + 2.5);
    }});
  }}
}}

let lastTick = 0;
function loop(ts) {{
  if (document.getElementById("chkSpin").checked && !dragging) yaw += 0.0055;
  if (playing && ts - lastTick > 220) {{
    lastTick = ts;
    const mx = parseInt(scrub.max);
    if (frameIdx < mx) {{ frameIdx++; scrub.value = frameIdx; updateSidebar(); }}
    else {{ playing = false; document.getElementById("playBtn").textContent = "▶ Play"; }}
  }}
  const W = wrap.clientWidth, H = wrap.clientHeight;
  ctx.clearRect(0, 0, W, H);
  if (tab === "voronoi") drawVoronoi(W, H);
  else if (tab === "body") drawBody(W, H);
  else drawTerrain(W, H);
  requestAnimationFrame(loop);
}}

setTab("voronoi");
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    out_html = os.path.join(ARTIFACT_DIR, "concept_greebling_trio_demo.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nSAVED 3-Tab Lit 3D Concept Studio -> {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB)")


def main():
    t0 = time.time()
    data = np.load(NPZ_MAIN)
    manifest = json.load(open(MANIFEST_MAIN))
    bank = json.load(open(CONCEPTS_PATH))
    concepts = bank["concepts"]
    catalog = manifest["catalog"]

    # Map SAMPLE_STEPS -> indices in main trajectory
    step_to_cat = {e["step"]: i for i, e in enumerate(catalog) if not e["is_twin"]}
    sel_cat = [step_to_cat[s] for s in SAMPLE_STEPS]

    U_steps = [preprocess_unit(data["h_n4_mean"][i]) for i in sel_cat]
    # Center + O(32) Procrustes align onto final Step 71k so local axes never spin across steps
    X_steps = [U - U.mean(axis=0, keepdims=True) for U in U_steps]
    U_f, S_f, _ = np.linalg.svd(X_steps[-1], full_matrices=False)
    Z_f = U_f[:, :32] * S_f[:32]
    Z_steps = []
    for X in X_steps:
        Ut, St, _ = np.linalg.svd(X, full_matrices=False)
        Zt = Ut[:, :32] * St[:32]
        R, _ = orthogonal_procrustes(Zt, Z_f)
        Z_steps.append(Zt @ R)

    demo1 = build_demo1_voronoi(U_steps, Z_steps, concepts, SAMPLE_STEPS)
    demo2 = build_demo2_multicontext()
    demo3 = build_demo3_terrain(U_steps, Z_steps, concepts, SAMPLE_STEPS)
    write_studio_html(demo1, demo2, demo3, SAMPLE_STEPS)
    print(f"Total build time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
