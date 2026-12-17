#!/usr/bin/env python3
"""
Build a balanced, non-cherry-picked 320-concept probe bank from the unified
Braid K->22 Physics & CS Prerequisite DAG (`braid_k22_physics_cs_dag.json`)
spanning all 7 Liberal Arts and all 5 Developmental Tiers (elementary -> college_upper).
"""
import json, os, re
from collections import Counter, defaultdict, deque

DAG_PATH = "/home/m/Code/Braid/data/taxonomy/braid_k22_physics_cs_dag.json"
OUT_PATH = "/home/m/Code/Braid/data/probes/platonic_greebling_concepts.json"

ARTS = [
    "art0_grammar",
    "art1_logic",
    "art2_rhetoric",
    "art3_arithmetic",
    "art4_geometry",
    "art5_harmonics",
    "art6_cosmology",
]

def first_sentence(text: str, max_chars: int = 190) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return ""
    # Split on sentence end
    m = re.search(r"^(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    if len(s) > max_chars:
        cut = s[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        s = cut + "."
    return s

def main():
    dag = json.load(open(DAG_PATH, "r", encoding="utf-8"))
    topics = dag["topics"]
    deps = dag["dependencies"]
    by_id = {t["id"]: t for t in topics}

    # Build undirected & directed adjacency on FULL DAG for true shortest-path distances
    adj_undir = defaultdict(set)
    parents_of = defaultdict(list)
    children_of = defaultdict(list)
    for e in deps:
        u, v = e["prerequisiteId"], e["topicId"]
        if u in by_id and v in by_id:
            adj_undir[u].add(v)
            adj_undir[v].add(u)
            parents_of[v].append(u)
            children_of[u].append(v)

    selected = {}

    def add_node(nid: str, reason: str):
        if nid not in selected and nid in by_id:
            selected[nid] = reason

    # 1. Include ALL 104 high_school + college_lower + college_upper Physics/CS nodes
    for t in topics:
        if t.get("tier") in ("high_school", "college_lower", "college_upper"):
            add_node(t["id"], "upper_spine")

    # 2. Include ALL 42 art5_harmonics nodes (smallest Art in DAG)
    for t in topics:
        if t.get("liberal_art") == "art5_harmonics":
            add_node(t["id"], "harmonics_all")

    # 3. Include immediate K-8 bridge parents of high_school nodes so the prerequisite spine stays connected
    hs_ids = [t["id"] for t in topics if t.get("tier") == "high_school"]
    bridge_candidates = set()
    for hid in hs_ids:
        for p in parents_of[hid]:
            if by_id[p].get("tier") in ("elementary", "middle_school"):
                bridge_candidates.add(p)
                # Also grab 1 grandparent along highest centrality for continuous roots
                gps = [gp for gp in parents_of[p] if by_id[gp].get("tier") == "elementary"]
                gps.sort(key=lambda x: -float(by_id[x].get("unified_centrality", 0.0)))
                if gps:
                    bridge_candidates.add(gps[0])
    # Cap bridge additions per art so we keep balanced representation (~45-50 per Art)
    art_target = 46  # 7 * 46 = 322 concepts total (42 for harmonics -> ~318-320 total)
    art_counts = Counter(by_id[nid]["liberal_art"] for nid in selected)

    for nid in sorted(bridge_candidates, key=lambda x: -float(by_id[x].get("unified_centrality", 0.0))):
        art = by_id[nid]["liberal_art"]
        if art_counts[art] < art_target:
            add_node(nid, "dag_bridge")
            art_counts[art] += 1

    # 4. Fill each Liberal Art to `art_target` by stratified depth sampling + unified_centrality
    #    Prefer nodes that have rich descriptions and span elementary + middle_school depths evenly
    by_art_pool = defaultdict(list)
    for t in topics:
        if t["id"] not in selected and t.get("liberal_art") in ARTS:
            by_art_pool[t["liberal_art"]].append(t)

    for art in ARTS:
        need = art_target - art_counts[art]
        if need <= 0:
            continue
        pool = by_art_pool[art]
        # Group by depth buckets so we span from d=0 roots to middle school cleanly
        by_depth = defaultdict(list)
        for t in pool:
            by_depth[int(t.get("depth", 0))].append(t)
        for d_val in by_depth:
            # Prefer high centrality & connected nodes
            by_depth[d_val].sort(
                key=lambda x: (
                    -float(x.get("unified_centrality", 0.0)),
                    -int(x.get("transitive_dependents", 0)),
                    x["id"],
                )
            )
        depths = sorted(by_depth.keys())
        picked = 0
        # Round-robin across depths for smooth developmental coverage
        while picked < need and depths:
            next_depths = []
            for d_val in depths:
                if picked >= need:
                    break
                if by_depth[d_val]:
                    cand = by_depth[d_val].pop(0)
                    add_node(cand["id"], "stratified_art_depth")
                    art_counts[art] += 1
                    picked += 1
                if by_depth[d_val]:
                    next_depths.append(d_val)
            depths = next_depths

    # Sort deterministically by (liberal_art index, depth, id)
    art_rank = {a: i for i, a in enumerate(ARTS)}
    sel_ids = sorted(
        selected.keys(),
        key=lambda nid: (
            art_rank.get(by_id[nid].get("liberal_art", ""), 99),
            int(by_id[nid].get("depth", 0)),
            nid,
        ),
    )
    sel_set = set(sel_ids)

    # Compute exact all-pairs undirected shortest-path distances on the FULL 1,914-node DAG
    # restricted to pairs within `sel_ids` (stored compactly as int8 matrix, -1 if disconnected)
    C = len(sel_ids)
    id_to_idx = {nid: i for i, nid in enumerate(sel_ids)}
    dist_mat = [[-1] * C for _ in range(C)]
    for i, src in enumerate(sel_ids):
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            du = dist[u]
            if du >= 12:  # cap BFS at distance 12
                continue
            for w in adj_undir[u]:
                if w not in dist:
                    dist[w] = du + 1
                    q.append(w)
        for j, dst in enumerate(sel_ids):
            if dst in dist:
                dist_mat[i][j] = dist[dst]

    # Collect induced prerequisite edges inside the selected bank
    induced_edges = []
    for e in deps:
        u, v = e["prerequisiteId"], e["topicId"]
        if u in sel_set and v in sel_set:
            induced_edges.append({
                "src": id_to_idx[u],
                "dst": id_to_idx[v],
                "src_id": u,
                "dst_id": v,
                "strength": e.get("strength", "hard"),
            })

    # Format concept prompts cleanly
    concepts = []
    for idx, nid in enumerate(sel_ids):
        t = by_id[nid]
        desc_short = first_sentence(t.get("description", ""))
        prompt = f"{t['name']}: {desc_short}" if desc_short else t["name"]
        concepts.append({
            "idx": idx,
            "id": nid,
            "name": t["name"],
            "prompt": prompt,
            "liberal_art": t["liberal_art"],
            "art_idx": art_rank[t["liberal_art"]],
            "tier": t.get("tier", "elementary"),
            "subject": t.get("subject", ""),
            "domain": t.get("domain", ""),
            "depth": int(t.get("depth", 0)),
            "centrality": round(float(t.get("unified_centrality", 0.0)), 4),
            "pick_reason": selected[nid],
        })

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out = {
        "name": "Braid Platonic Progressive-Greebling Concept Bank v1",
        "num_concepts": C,
        "arts": ARTS,
        "concepts": concepts,
        "induced_edges": induced_edges,
        "dag_dist_matrix": dist_mat,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Saved {C} concepts -> {OUT_PATH}")
    print("Art breakdown:", Counter(c["liberal_art"] for c in concepts))
    print("Tier breakdown:", Counter(c["tier"] for c in concepts))
    print(f"Induced direct prerequisite edges: {len(induced_edges)}")
    connected_pairs = sum(1 for i in range(C) for j in range(i + 1, C) if dist_mat[i][j] > 0)
    total_pairs = C * (C - 1) // 2
    print(f"Connected DAG concept pairs (d<=12): {connected_pairs} / {total_pairs} ({100*connected_pairs/total_pairs:.1f}%)")
    print("Sample prompts:")
    for i in [0, 60, 150, 220, C - 1]:
        c = concepts[i]
        print(f"  [{c['idx']:3d}] ({c['liberal_art']} | {c['tier']} | d={c['depth']}) {c['prompt'][:110]}")

if __name__ == "__main__":
    main()
