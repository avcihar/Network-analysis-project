from __future__ import annotations

"""Interactive Animated Full-Graph Canvas Explorer for FlavorGraph.

Renders ALL 2,675 ingredient nodes and up to ALL 56,941 PPMI edges of G_proj,
plus the 20-cuisine Bipartite Recipe Universe (G_bi), inside a zero-dependency,
offline-capable, 60-FPS HiDPI HTML5 Canvas component with:
- Smooth cursor-centered Zoom In / Zoom Out, Pan, and elastic Node Dragging
- Spring-interpolated animated morphing across 4 network views:
    1. Flavor Galaxy (Node2Vec 64D -> 2D PCA + community blend)
    2. Louvain Communities (7 glowing orbital flavor families)
    3. Bridge & Hub Hierarchy (concentric radial betweenness / weighted degree)
    4. Bipartite Universe (20 world cuisines + sampled recipes <-> ingredients)
- Living ambient animations: harmonic node drift, glowing pulse particles
  traveling along PPMI highways, rippling hub halos, and Cinematic Auto-Tour
- Live ingredient search (all 2,675 nodes), click-to-inspect ego-network HUD,
  interactive community filters, edge-density slider up to all 56,941 edges,
  and live Small-World BFS Shortest-Path laser animator
- 1-click Dark Cosmos / Light Projector theme toggle
"""

import json
import math
import pickle
import random
from collections import Counter
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.decomposition import PCA

from src.config import (
    LOUVAIN_CLUSTERS_PATH,
    NODE_METRICS_PATH,
    PROJECTION_PMI_PATH,
    RECIPE_SETS_PATH,
)
from src.contracts import ATTR_WEIGHT
from src.engine import _load_node2vec_vectors

COMMUNITY_META: dict[int, tuple[str, str]] = {
    0: ("Mediterranean / Italian", "#2DD4BF"),
    1: ("Seasoning Minicubes", "#F472B6"),
    2: ("Indian / South Asian", "#F59E0B"),
    3: ("Mexican / Tex-Mex", "#34D399"),
    4: ("Baking & Dessert", "#A78BFA"),
    5: ("East & SE Asian", "#FB7185"),
    6: ("Cajun / Southern US", "#60A5FA"),
}

COMMUNITY_META_LIGHT: dict[int, str] = {
    0: "#0F766E",
    1: "#DB2777",
    2: "#D97706",
    3: "#059669",
    4: "#7C3AED",
    5: "#E11D48",
    6: "#2563EB",
}

CUISINE_COLORS: list[str] = [
    "#2DD4BF", "#F59E0B", "#FB7185", "#A78BFA", "#34D399",
    "#60A5FA", "#F472B6", "#FBBF24", "#38BDF8", "#FB923C",
    "#4ADE80", "#C084FC", "#F87171", "#22D3EE", "#A3E635",
    "#E879F9", "#FACC15", "#818CF8", "#2DD4BF", "#FB7185",
]


def _normalize_coords(xs: np.ndarray, ys: np.ndarray, span: float = 0.92) -> tuple[np.ndarray, np.ndarray]:
    """Centers and normalizes 2D coordinate arrays symmetrically into [-span, span]."""
    x_c = xs - float(np.mean(xs))
    y_c = ys - float(np.mean(ys))
    scale = max(float(np.max(np.abs(x_c))), float(np.max(np.abs(y_c))), 1e-6)
    return (x_c / scale) * span, (y_c / scale) * span


@st.cache_resource(show_spinner=False)
def prepare_full_graph_payload() -> dict[str, Any]:
    """Builds compact JSON-serializable payload containing ALL G_proj nodes/edges & G_bi view."""
    df = pd.read_csv(NODE_METRICS_PATH)
    with PROJECTION_PMI_PATH.open("rb") as fh:
        g_proj: nx.Graph = pickle.load(fh)
    with RECIPE_SETS_PATH.open("rb") as fh:
        recipe_sets: dict[int, dict[str, Any]] = pickle.load(fh)

    clusters = json.loads(LOUVAIN_CLUSTERS_PATH.read_text(encoding="utf-8"))
    global_metrics = clusters.get("global_metrics", {})

    # Compute exact G_bi counts directly from recipe_sets (avoids redundant 18MB pickle load)
    all_bi_ings: set[str] = set()
    bi_edges = 0
    for entry in recipe_sets.values():
        ings = entry["ingredients"]
        bi_edges += len(ings)
        all_bi_ings.update(ings)
    bi_nodes = len(recipe_sets) + len(all_bi_ings)

    wv = _load_node2vec_vectors()

    # Order nodes by descending weighted_degree so indices 0..k are always the top hubs
    df = df.sort_values(by=["weighted_degree", "degree"], ascending=False).reset_index(drop=True)
    names: list[str] = df["ingredient"].astype(str).tolist()
    n_nodes = len(names)
    idx_of = {name: i for i, name in enumerate(names)}

    # --- Layout 0: Flavor Galaxy (Node2Vec 64D -> 2D PCA blended with community anchors) ---
    emb = np.zeros((n_nodes, 64), dtype=np.float32)
    for i, name in enumerate(names):
        if name in wv:
            emb[i] = wv[name]
    pca_xy = PCA(n_components=2, random_state=42).fit_transform(emb)
    px, py = _normalize_coords(pca_xy[:, 0], pca_xy[:, 1], span=0.88)

    # Community hexagonal anchors for clean visual separation across widescreen canvas
    comm_angles = {0: 0.32, 4: 1.38, 6: 2.48, 3: 3.46, 2: 4.58, 5: 5.58, 1: 0.88}
    comm_radii = {0: 0.68, 4: 0.68, 6: 0.66, 3: 0.66, 2: 0.64, 5: 0.68, 1: 0.94}

    gx = np.zeros(n_nodes, dtype=np.float32)
    gy = np.zeros(n_nodes, dtype=np.float32)
    for i, row in df.iterrows():
        cid = int(row["community_id"])
        ang = comm_angles.get(cid, 0.0)
        rad = comm_radii.get(cid, 0.58)
        ax_c = math.cos(ang) * rad * 1.22
        ay_c = math.sin(ang) * rad * 0.94
        gx[i] = 0.56 * (px[i] * 1.15) + 0.44 * ax_c
        gy[i] = 0.56 * (py[i] * 0.94) + 0.44 * ay_c
    gx, gy = _normalize_coords(gx, gy, span=0.96)
    gx = gx * 1.18
    gy = gy * 0.92

    # --- Layout 1: Louvain Orbital Galaxies (Golden-angle phyllotaxis inside each cluster) ---
    lx = np.zeros(n_nodes, dtype=np.float32)
    ly = np.zeros(n_nodes, dtype=np.float32)
    comm_members: dict[int, list[int]] = {}
    for i, row in df.iterrows():
        comm_members.setdefault(int(row["community_id"]), []).append(i)

    golden = 2.399963229728653
    for cid, member_indices in comm_members.items():
        ang = comm_angles.get(cid, 0.0)
        rad = comm_radii.get(cid, 0.58)
        cx = math.cos(ang) * rad
        cy = math.sin(ang) * rad
        m_cnt = len(member_indices)
        max_r = 0.04 if m_cnt <= 5 else min(0.285, 0.11 + 0.00027 * m_cnt)
        for rank, idx in enumerate(member_indices):
            r_local = max_r * math.sqrt((rank + 0.35) / max(m_cnt, 1))
            theta = rank * golden + cid * 0.7
            lx[idx] = cx + r_local * math.cos(theta)
            ly[idx] = cy + r_local * math.sin(theta)
    lx, ly = _normalize_coords(lx, ly, span=0.93)

    # --- Layout 2: Concentric Radial Bridge & Hub Hierarchy ---
    rx = np.zeros(n_nodes, dtype=np.float32)
    ry = np.zeros(n_nodes, dtype=np.float32)
    betw_vals = df["betweenness_centrality"].to_numpy(dtype=np.float64)
    wdeg_vals = df["weighted_degree"].to_numpy(dtype=np.float64)
    # Composite prominence score putting bridges + hubs in glowing center
    prominence = (
        0.55 * (betw_vals / max(float(betw_vals.max()), 1e-9))
        + 0.45 * (wdeg_vals / max(float(wdeg_vals.max()), 1e-9))
    )
    order_prom = np.argsort(-prominence)
    rank_prom = np.empty(n_nodes, dtype=np.int32)
    rank_prom[order_prom] = np.arange(n_nodes)

    comm_sector_order = [0, 6, 4, 2, 5, 3, 1]
    sector_base = {cid: idx * (2.0 * math.pi / 6.0) for idx, cid in enumerate(comm_sector_order[:6])}
    sector_base[1] = 0.85

    comm_rank_counter: Counter[int] = Counter()
    for i in order_prom:
        cid = int(df.at[i, "community_id"])
        frac = float(rank_prom[i]) / max(n_nodes - 1, 1)
        # Non-linear radius spreads core bridges clearly so top 25 never collide
        r_ring = 0.04 + 0.89 * (frac ** 0.56)
        local_idx = comm_rank_counter[cid]
        comm_rank_counter[cid] += 1
        if rank_prom[i] < 16:
            theta = rank_prom[i] * golden
        else:
            spread = (2.0 * math.pi / 6.4)
            offset = (((local_idx * 0.6180339887) % 1.0) - 0.5) * spread
            theta = sector_base.get(cid, 0.0) + offset
        rx[i] = r_ring * math.cos(theta)
        ry[i] = r_ring * math.sin(theta)
    rx, ry = _normalize_coords(rx, ry, span=0.93)

    # --- Edges: ALL 56,941 edges sorted by descending PPMI weight ---
    raw_edges: list[tuple[float, int, int]] = []
    for u, v, data in g_proj.edges(data=True):
        iu = idx_of.get(str(u))
        iv = idx_of.get(str(v))
        if iu is None or iv is None:
            continue
        w = float(data.get(ATTR_WEIGHT, 0.0))
        if iu > iv:
            iu, iv = iv, iu
        raw_edges.append((w, iu, iv))
    raw_edges.sort(key=lambda item: -item[0])

    # Compact flat integer array [u0, v0, w100_0, ...] -> ~680 KB for all 56,941 edges
    flat_edges: list[int] = []
    for w, iu, iv in raw_edges:
        flat_edges.append(iu)
        flat_edges.append(iv)
        flat_edges.append(int(round(w * 100.0)))

    # --- Bipartite Universe Layer: 20 Cuisines + 360 Representative Recipes ---
    cuisines_counter = Counter(entry["cuisine"] for entry in recipe_sets.values())
    cuisines_sorted = [c for c, _ in cuisines_counter.most_common()]
    cuisine_nodes: list[dict[str, Any]] = []
    cuisine_pos: dict[str, tuple[float, float]] = {}

    for c_idx, cname in enumerate(cuisines_sorted):
        ang = -math.pi / 2.0 + (2.0 * math.pi * c_idx) / len(cuisines_sorted)
        cx = math.cos(ang) * 0.94
        cy = math.sin(ang) * 0.94
        cuisine_pos[cname] = (cx, cy)
        cuisine_nodes.append(
            {
                "id": cname,
                "label": cname.replace("_", " ").title().replace("Us", "US"),
                "count": int(cuisines_counter[cname]),
                "x": round(cx, 4),
                "y": round(cy, 4),
                "color": CUISINE_COLORS[c_idx % len(CUISINE_COLORS)],
            }
        )

    rng = random.Random(42)
    by_cuisine: dict[str, list[tuple[int, list[int]]]] = {c: [] for c in cuisines_sorted}
    for rid, entry in recipe_sets.items():
        c = entry["cuisine"]
        ing_ids = [idx_of[ing] for ing in entry["ingredients"] if ing in idx_of]
        if 4 <= len(ing_ids) <= 12:
            by_cuisine[c].append((int(rid), ing_ids))

    bipartite_recipes: list[dict[str, Any]] = []
    for c_idx, cname in enumerate(cuisines_sorted):
        pool = by_cuisine[cname]
        rng.shuffle(pool)
        picked = pool[:18]  # 20 cuisines x 18 = 360 real bipartite recipes
        cx, cy = cuisine_pos[cname]
        base_ang = math.atan2(cy, cx)
        for r_idx, (rid, ing_ids) in enumerate(picked):
            arc_offset = ((r_idx / max(len(picked) - 1, 1)) - 0.5) * 0.24
            r_rad = 0.72 + (r_idx % 3) * 0.045
            bx = math.cos(base_ang + arc_offset) * r_rad
            by = math.sin(base_ang + arc_offset) * r_rad
            bipartite_recipes.append(
                {
                    "id": rid,
                    "c": c_idx,
                    "x": round(bx, 4),
                    "y": round(by, 4),
                    "ings": ing_ids[:8],
                }
            )

    # Compact node list:
    # [name, deg, wdeg, betw, clust, comm, staple, gx, gy, lx, ly, rx, ry]
    nodes_compact: list[list[Any]] = []
    for i, row in df.iterrows():
        nodes_compact.append(
            [
                names[i],
                int(row["degree"]),
                round(float(row["weighted_degree"]), 1),
                round(float(row["betweenness_centrality"]), 5),
                round(float(row["clustering_coefficient"]), 3),
                int(row["community_id"]),
                1 if bool(row["is_staple"]) else 0,
                round(float(gx[i]), 4),
                round(float(gy[i]), 4),
                round(float(lx[i]), 4),
                round(float(ly[i]), 4),
                round(float(rx[i]), 4),
                round(float(ry[i]), 4),
            ]
        )

    communities_info = []
    sizes = df["community_id"].value_counts()
    for cid, (label, dark_col) in COMMUNITY_META.items():
        communities_info.append(
            {
                "id": cid,
                "name": label,
                "count": int(sizes.get(cid, 0)),
                "dark": dark_col,
                "light": COMMUNITY_META_LIGHT[cid],
            }
        )

    return {
        "stats": {
            "proj_nodes": n_nodes,
            "proj_edges": len(raw_edges),
            "bi_nodes": bi_nodes,
            "bi_edges": bi_edges,
            "modularity": round(float(global_metrics.get("modularity", 0.4624)), 4),
            "avg_path": round(float(global_metrics.get("avg_shortest_path", 2.26)), 2),
            "diameter": int(global_metrics.get("diameter", 4)),
            "density": round(float(global_metrics.get("density", 0.0159)), 4),
        },
        "communities": communities_info,
        "nodes": nodes_compact,
        "edges": flat_edges,
        "cuisines": cuisine_nodes,
        "recipes": bipartite_recipes,
    }


def build_full_graph_html(payload: dict[str, Any]) -> str:
    """Generates self-contained 60-FPS animated HTML5 Canvas explorer."""
    data_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  :root {{
    --bg: #070D19;
    --bg2: #0F172A;
    --panel: rgba(15, 23, 42, 0.84);
    --panel-border: rgba(148, 163, 184, 0.24);
    --text: #F8FAFC;
    --muted: #94A3B8;
    --accent: #38BDF8;
    --accent-bg: rgba(56, 189, 248, 0.16);
    --chip-bg: rgba(30, 41, 59, 0.85);
    --hover: rgba(51, 65, 85, 0.9);
  }}
  body.light {{
    --bg: #F8FAFC;
    --bg2: #FFFFFF;
    --panel: rgba(255, 255, 255, 0.92);
    --panel-border: rgba(15, 23, 42, 0.16);
    --text: #0F172A;
    --muted: #475569;
    --accent: #0F766E;
    --accent-bg: rgba(15, 118, 110, 0.12);
    --chip-bg: rgba(241, 245, 249, 0.95);
    --hover: rgba(226, 232, 240, 0.95);
  }}
  * {{ box-sizing: border-box; user-select: none; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%;
    overflow: hidden; background: var(--bg); color: var(--text);
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
  }}
  #stage {{
    position: relative; width: 100%; height: 760px;
    border-radius: 14px; overflow: hidden;
    border: 1.5px solid var(--panel-border);
    background: radial-gradient(circle at 50% 48%, var(--bg2) 0%, var(--bg) 78%);
  }}
  canvas {{
    position: absolute; inset: 0; width: 100%; height: 100%; display: block;
    cursor: grab;
  }}
  canvas.grabbing {{ cursor: grabbing; }}
  canvas.pointer {{ cursor: pointer; }}

  /* Top HUD Bar */
  .top-bar {{
    position: absolute; top: 12px; left: 12px; right: 12px;
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    justify-content: space-between; pointer-events: none; z-index: 10;
  }}
  .hud-group {{
    display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
    background: var(--panel); border: 1px solid var(--panel-border);
    backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    padding: 6px 8px; border-radius: 11px; pointer-events: auto;
    box-shadow: 0 8px 24px rgba(0,0,0,0.22);
  }}
  .btn {{
    appearance: none; border: 1px solid transparent; background: transparent;
    color: var(--text); font-size: 12.5px; font-weight: 700;
    padding: 6px 10px; border-radius: 8px; cursor: pointer;
    transition: all 0.18s ease; white-space: nowrap;
  }}
  .btn:hover {{ background: var(--hover); }}
  .btn.active {{
    background: var(--accent-bg); border-color: var(--accent); color: var(--accent);
  }}
  .btn.tour-on {{
    background: rgba(245, 158, 11, 0.22); border-color: #F59E0B; color: #F59E0B;
    animation: pulseGlow 1.5s infinite;
  }}
  @keyframes pulseGlow {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.45); }}
    50% {{ box-shadow: 0 0 0 6px rgba(245, 158, 11, 0); }}
  }}

  /* Search box */
  .search-wrap {{ position: relative; }}
  .search-input {{
    width: 195px; padding: 6px 10px; border-radius: 8px;
    border: 1px solid var(--panel-border); background: var(--chip-bg);
    color: var(--text); font-size: 12.5px; font-weight: 600; outline: none;
    user-select: text;
  }}
  .search-input:focus {{ border-color: var(--accent); }}
  .search-dd {{
    position: absolute; top: 36px; left: 0; width: 240px; max-height: 230px;
    overflow-y: auto; background: var(--panel); border: 1px solid var(--panel-border);
    border-radius: 10px; display: none; z-index: 30;
    box-shadow: 0 12px 28px rgba(0,0,0,0.35);
  }}
  .search-item {{
    padding: 7px 10px; font-size: 12.5px; cursor: pointer;
    display: flex; justify-content: space-between; align-items: center;
    border-bottom: 1px solid rgba(148,163,184,0.1);
  }}
  .search-item:hover {{ background: var(--hover); }}
  .search-dot {{
    width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 7px;
  }}

  /* Shortest Path Panel */
  #path-panel {{
    position: absolute; top: 68px; left: 12px; display: none; z-index: 15;
    background: var(--panel); border: 1px solid var(--panel-border);
    backdrop-filter: blur(10px); padding: 10px 12px; border-radius: 11px;
    box-shadow: 0 10px 26px rgba(0,0,0,0.3); gap: 8px; align-items: center;
    flex-wrap: wrap;
  }}
  #path-panel.open {{ display: flex; }}
  .path-badge {{
    font-size: 12px; font-weight: 700; color: #F59E0B;
    background: rgba(245,158,11,0.14); padding: 4px 9px; border-radius: 999px;
    border: 1px solid rgba(245,158,11,0.4);
  }}

  /* Tour Subtitle Banner */
  #tour-banner {{
    position: absolute; top: 68px; left: 50%; transform: translateX(-50%);
    background: var(--panel); border: 1.5px solid #F59E0B;
    backdrop-filter: blur(10px); padding: 8px 18px; border-radius: 999px;
    font-size: 13px; font-weight: 700; color: var(--text);
    box-shadow: 0 10px 28px rgba(0,0,0,0.32); display: none; z-index: 14;
    white-space: nowrap;
  }}
  #tour-banner.show {{ display: block; }}

  /* Bottom Bar: Communities + Edge Density Slider */
  .bottom-bar {{
    position: absolute; bottom: 12px; left: 12px; right: 12px;
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    justify-content: space-between; pointer-events: none; z-index: 10;
  }}
  .comm-pills {{
    display: flex; flex-wrap: wrap; gap: 5px; max-width: 68%;
  }}
  .cpill {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
    background: var(--chip-bg); border: 1px solid var(--panel-border);
    color: var(--text); cursor: pointer; transition: all 0.16s ease;
  }}
  .cpill:hover {{ transform: translateY(-1px); border-color: var(--accent); }}
  .cpill.dim {{ opacity: 0.34; }}
  .cpill .dot {{ width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }}

  .slider-wrap {{
    display: flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 700;
  }}
  .slider-wrap input[type="range"] {{
    width: 118px; accent-color: var(--accent); cursor: pointer;
  }}
  .stat-pill {{
    font-family: Consolas, monospace; font-size: 11.5px; color: var(--muted);
    padding: 2px 6px; border-radius: 6px; background: var(--chip-bg);
  }}

  /* Right Inspector Drawer */
  #inspector {{
    position: absolute; top: 68px; right: 12px; width: 278px; max-height: 580px;
    overflow-y: auto; background: var(--panel); border: 1px solid var(--panel-border);
    backdrop-filter: blur(12px); border-radius: 12px; padding: 13px 14px;
    box-shadow: 0 14px 36px rgba(0,0,0,0.34); display: none; z-index: 16;
  }}
  #inspector.open {{ display: block; }}
  .ins-head {{
    display: flex; justify-content: space-between; align-items: flex-start; gap: 8px;
    margin-bottom: 8px;
  }}
  .ins-title {{ font-size: 17px; font-weight: 800; line-height: 1.2; word-break: break-word; }}
  .ins-close {{
    border: none; background: transparent; color: var(--muted);
    font-size: 16px; font-weight: 800; cursor: pointer; padding: 0 4px;
  }}
  .ins-close:hover {{ color: var(--text); }}
  .ins-badges {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 10px; }}
  .ins-badge {{
    font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 999px;
    background: var(--chip-bg); border: 1px solid var(--panel-border);
  }}
  .ins-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 11px;
  }}
  .ins-kpi {{
    background: var(--chip-bg); border-radius: 8px; padding: 6px 8px;
    border: 1px solid var(--panel-border);
  }}
  .ins-kpi .k {{ font-size: 10.5px; color: var(--muted); font-weight: 600; }}
  .ins-kpi .v {{ font-size: 14px; font-weight: 800; font-family: Consolas, monospace; }}
  .ins-sub {{ font-size: 11px; font-weight: 800; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin: 8px 0 6px; }}
  .nbr-item {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 5px 8px; border-radius: 7px; font-size: 12px; cursor: pointer;
    margin-bottom: 3px; background: var(--chip-bg);
    transition: background 0.14s ease;
  }}
  .nbr-item:hover {{ background: var(--hover); }}
  .nbr-w {{ font-family: Consolas, monospace; font-weight: 700; color: var(--accent); font-size: 11.5px; }}

  /* Floating Hover Tooltip */
  #tooltip {{
    position: absolute; pointer-events: none; display: none; z-index: 25;
    background: var(--panel); border: 1px solid var(--panel-border);
    backdrop-filter: blur(8px); padding: 7px 10px; border-radius: 9px;
    font-size: 12px; box-shadow: 0 8px 22px rgba(0,0,0,0.32); max-width: 230px;
  }}
  #tooltip .tt-name {{ font-weight: 800; font-size: 13px; margin-bottom: 2px; }}
  #tooltip .tt-meta {{ color: var(--muted); font-size: 11.2px; line-height: 1.35; }}

  /* Zoom Controls (Bottom Right Floating Stack above bottom bar) */
  .zoom-stack {{
    position: absolute; right: 14px; bottom: 72px;
    display: flex; flex-direction: column; gap: 5px; z-index: 12;
  }}
  .zbtn {{
    width: 34px; height: 34px; border-radius: 9px;
    background: var(--panel); border: 1px solid var(--panel-border);
    color: var(--text); font-size: 16px; font-weight: 800; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 4px 14px rgba(0,0,0,0.22); transition: all 0.15s ease;
  }}
  .zbtn:hover {{ background: var(--hover); border-color: var(--accent); }}
</style>
</head>
<body>
<div id="stage">
  <canvas id="canvas"></canvas>

  <!-- TOP CONTROLS -->
  <div class="top-bar">
    <div class="hud-group" id="mode-group">
      <button class="btn active" data-mode="galaxy">🌌 Lezzet Galaksisi</button>
      <button class="btn" data-mode="louvain">🎯 Louvain Kümeleri</button>
      <button class="btn" data-mode="radial">🌉 Köprü Hiyerarşisi</button>
      <button class="btn" data-mode="bipartite">🔗 Bipartite Evren</button>
    </div>

    <div class="hud-group">
      <div class="search-wrap">
        <input id="search" class="search-input" type="text" placeholder="🔍 Malzeme ara (2.675)..." autocomplete="off" />
        <div id="search-dd" class="search-dd"></div>
      </div>
      <button class="btn" id="btn-tour" title="Otomatik sinematik kamera turu">🎬 Otomatik Tur</button>
      <button class="btn" id="btn-path" title="İki malzeme arasında küçük dünya en kısa yolu">⚡ En Kısa Yol</button>
      <button class="btn active" id="btn-anim" title="Canlı enerji parçacıkları ve nefes animasyonu">✨ Animasyon</button>
      <button class="btn" id="btn-theme" title="Koyu Uzay / Açık Projeksiyon modu">☀️ Projeksiyon</button>
    </div>
  </div>

  <!-- SHORTEST PATH FINDER BAR -->
  <div id="path-panel">
    <span style="font-size:12px;font-weight:800;">⚡ Küçük Dünya Yolu:</span>
    <input id="path-src" class="search-input" style="width:135px;" value="turmeric" placeholder="Başlangıç..." />
    <span style="font-weight:800;color:var(--muted);">→</span>
    <input id="path-dst" class="search-input" style="width:145px;" value="parmesan cheese" placeholder="Hedef..." />
    <button class="btn active" id="btn-run-path">Bul &amp; Odaklan</button>
    <button class="btn" id="btn-clear-path">Temizle</button>
    <span id="path-status" class="path-badge" style="display:none;"></span>
  </div>

  <!-- AUTO TOUR BANNER -->
  <div id="tour-banner"></div>

  <!-- RIGHT INSPECTOR DRAWER -->
  <div id="inspector">
    <div class="ins-head">
      <div class="ins-title" id="ins-name">-</div>
      <button class="ins-close" id="ins-close">✕</button>
    </div>
    <div class="ins-badges" id="ins-badges"></div>
    <div class="ins-grid" id="ins-grid"></div>
    <button class="btn active" id="ins-path-from" style="width:100%;margin-bottom:8px;">⚡ Bu malzemeden En Kısa Yol bul</button>
    <div class="ins-sub">En Güçlü PPMI Komşuları (tıkla ve uç)</div>
    <div id="ins-nbrs"></div>
  </div>

  <!-- FLOATING ZOOM BUTTONS -->
  <div class="zoom-stack">
    <button class="zbtn" id="z-in" title="Yakınlaş (Zoom In)">+</button>
    <button class="zbtn" id="z-out" title="Uzaklaş (Zoom Out)">−</button>
    <button class="zbtn" id="z-reset" title="Görünümü Sıfırla">⟲</button>
  </div>

  <!-- HOVER TOOLTIP -->
  <div id="tooltip">
    <div class="tt-name" id="tt-name"></div>
    <div class="tt-meta" id="tt-meta"></div>
  </div>

  <!-- BOTTOM COMMUNITIES & EDGE DENSITY -->
  <div class="bottom-bar">
    <div class="hud-group comm-pills" id="comm-pills"></div>
    <div class="hud-group slider-wrap">
      <span>Kenarlar:</span>
      <input id="edge-slider" type="range" min="1500" max="56941" step="500" value="8000" />
      <span class="stat-pill" id="edge-label">8.000 / 56.941</span>
      <span class="stat-pill" id="zoom-label">1.0×</span>
    </div>
  </div>
</div>

<script>
(() => {{
  const DATA = {data_json};
  const NODES_RAW = DATA.nodes;
  const EDGES_FLAT = DATA.edges;
  const COMMS = DATA.communities;
  const CUISINES = DATA.cuisines;
  const RECIPES = DATA.recipes;
  const TOTAL_EDGES = Math.floor(EDGES_FLAT.length / 3);
  const N = NODES_RAW.length;

  // Build rich node objects & adjacency lists (all 56,941 edges!)
  const commById = {{}};
  COMMS.forEach(c => {{ commById[c.id] = c; }});

  const nodes = NODES_RAW.map((r, i) => ({{
    idx: i,
    name: r[0],
    deg: r[1],
    wdeg: r[2],
    betw: r[3],
    clust: r[4],
    comm: r[5],
    staple: r[6] === 1,
    gx: r[7], gy: r[8],
    lx: r[9], ly: r[10],
    rx: r[11], ry: r[12],
    x: r[7], y: r[8],
    tx: r[7], ty: r[8],
    vx: 0, vy: 0,
    phase: (i * 1.6180339) % (Math.PI * 2),
    radius: Math.max(1.55, Math.min(11.5, 1.45 + Math.sqrt(r[2]) * 0.30)),
    nbrs: []
  }}));

  const nameToIdx = new Map();
  nodes.forEach((n, i) => nameToIdx.set(n.name.toLowerCase(), i));

  // Build adjacency lists once (fast ~35ms for 56,941 edges)
  for (let e = 0; e < EDGES_FLAT.length; e += 3) {{
    const u = EDGES_FLAT[e];
    const v = EDGES_FLAT[e + 1];
    const w = EDGES_FLAT[e + 2] / 100.0;
    nodes[u].nbrs.push([v, w]);
    nodes[v].nbrs.push([u, w]);
  }}
  // Sort each node's neighbors by PPMI desc (already mostly sorted since EDGES_FLAT is sorted!)
  for (let i = 0; i < N; i++) {{
    if (nodes[i].nbrs.length > 1) nodes[i].nbrs.sort((a, b) => b[1] - a[1]);
  }}

  // State
  let mode = "galaxy"; // galaxy | louvain | radial | bipartite
  let isLight = false;
  let animateOn = true;
  let edgeLimit = 8000;
  let activeComm = null; // null = all communities
  let selectedIdx = null;
  let selectedCuisine = null;
  let hoveredIdx = null;
  let hoveredCuisine = null;
  let pathNodes = []; // array of node indices for animated shortest path
  let pathEdgePairs = new Set();

  // Camera state (world coords in [-1.1, 1.1] mapped to canvas center)
  let camX = 0, camY = 0, camZoom = 1.0;
  let targetCamX = 0, targetCamY = 0, targetCamZoom = 1.0;
  let dragMode = null; // "pan" | "node" | null
  let dragNodeIdx = null;
  let lastMouseX = 0, lastMouseY = 0;
  let pointerDownX = 0, pointerDownY = 0;

  // Offscreen static edge cache for buttery 60-FPS even with ALL 56,941 edges!
  const edgeCache = document.createElement("canvas");
  const edgeCtx = edgeCache.getContext("2d");
  let edgeCacheDirty = true;
  let cacheSettleFrames = 0;

  // Main Canvas
  const stage = document.getElementById("stage");
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  let W = 1000, H = 760, DPR = 1, BASE_SCALE = 330;

  function resize() {{
    const rect = stage.getBoundingClientRect();
    W = Math.max(320, rect.width);
    H = Math.max(400, rect.height);
    DPR = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * DPR);
    canvas.height = Math.round(H * DPR);
    edgeCache.width = canvas.width;
    edgeCache.height = canvas.height;
    BASE_SCALE = Math.min(W, H) * 0.425;
    edgeCacheDirty = true;
  }}
  resize();
  window.addEventListener("resize", resize);

  function worldToScreen(wx, wy) {{
    return [
      W * 0.5 + (wx - camX) * BASE_SCALE * camZoom,
      H * 0.5 + (wy - camY) * BASE_SCALE * camZoom,
    ];
  }}
  function screenToWorld(sx, sy) {{
    return [
      (sx - W * 0.5) / (BASE_SCALE * camZoom) + camX,
      (sy - H * 0.5) / (BASE_SCALE * camZoom) + camY,
    ];
  }}

  function nodeColor(n) {{
    const cm = commById[n.comm];
    return isLight ? cm.light : cm.dark;
  }}

  // Set layout targets (smooth spring morph!)
  function setMode(newMode) {{
    mode = newMode;
    if (mode !== "bipartite") selectedCuisine = null;
    document.querySelectorAll("#mode-group .btn").forEach(b => {{
      b.classList.toggle("active", b.dataset.mode === mode);
    }});
    for (let i = 0; i < N; i++) {{
      const n = nodes[i];
      if (mode === "galaxy") {{ n.tx = n.gx; n.ty = n.gy; }}
      else if (mode === "louvain") {{ n.tx = n.lx; n.ty = n.ly; }}
      else if (mode === "radial") {{ n.tx = n.rx; n.ty = n.ry; }}
      else if (mode === "bipartite") {{
        // Compact ingredients cleanly inside inner r <= 0.55 core while 20 cuisines & 360 recipes orbit outside!
        n.tx = n.gx * 0.56;
        n.ty = n.gy * 0.56;
      }}
    }}
    edgeCacheDirty = true;
    cacheSettleFrames = 45;
  }}

  // Ambient glowing particles traveling along top PPMI highways
  const NUM_PARTICLES = 140;
  const particles = [];
  function initParticles() {{
    particles.length = 0;
    const pool = Math.min(TOTAL_EDGES, 2600);
    for (let i = 0; i < NUM_PARTICLES; i++) {{
      const eIdx = Math.floor(Math.random() * pool) * 3;
      particles.push({{
        u: EDGES_FLAT[eIdx],
        v: EDGES_FLAT[eIdx + 1],
        t: Math.random(),
        speed: 0.004 + Math.random() * 0.008,
      }});
    }}
  }}
  initParticles();

  // Build Community Filter Pills
  const commContainer = document.getElementById("comm-pills");
  COMMS.forEach(c => {{
    const el = document.createElement("button");
    el.className = "cpill";
    el.dataset.cid = c.id;
    el.innerHTML = `<span class="dot" style="background:${{c.dark}}"></span><span>${{c.name}} (${{c.count}})</span>`;
    el.addEventListener("click", () => {{
      stopTour();
      activeComm = (activeComm === c.id) ? null : c.id;
      updateCommPills();
      edgeCacheDirty = true;
    }});
    commContainer.appendChild(el);
  }});
  function updateCommPills() {{
    document.querySelectorAll(".cpill").forEach(el => {{
      const cid = Number(el.dataset.cid);
      const col = isLight ? commById[cid].light : commById[cid].dark;
      el.querySelector(".dot").style.background = col;
      el.classList.toggle("dim", activeComm !== null && activeComm !== cid);
    }});
  }}

  // Search Autocomplete across ALL 2,675 nodes
  const searchInput = document.getElementById("search");
  const searchDD = document.getElementById("search-dd");
  searchInput.addEventListener("input", () => {{
    const q = searchInput.value.trim().toLowerCase();
    if (!q) {{ searchDD.style.display = "none"; return; }}
    const matches = [];
    for (let i = 0; i < N && matches.length < 18; i++) {{
      if (nodes[i].name.toLowerCase().includes(q)) matches.push(nodes[i]);
    }}
    if (!matches.length) {{ searchDD.style.display = "none"; return; }}
    searchDD.innerHTML = matches.map(n => {{
      const col = nodeColor(n);
      return `<div class="search-item" data-idx="${{n.idx}}">
        <span><span class="search-dot" style="background:${{col}}"></span><b>${{n.name}}</b></span>
        <span style="font-family:Consolas,monospace;font-size:11px;color:var(--muted);">k=${{n.deg}}</span>
      </div>`;
    }}).join("");
    searchDD.style.display = "block";
    searchDD.querySelectorAll(".search-item").forEach(item => {{
      item.addEventListener("click", () => {{
        const idx = Number(item.dataset.idx);
        selectNode(idx, true);
        searchInput.value = nodes[idx].name;
        searchDD.style.display = "none";
      }});
    }});
  }});
  searchInput.addEventListener("keydown", e => {{
    if (e.key === "Enter") {{
      const q = searchInput.value.trim().toLowerCase();
      if (nameToIdx.has(q)) {{
        selectNode(nameToIdx.get(q), true);
        searchDD.style.display = "none";
      }} else {{
        const first = searchDD.querySelector(".search-item");
        if (first) first.click();
      }}
    }}
  }});
  document.addEventListener("click", e => {{
    if (!e.target.closest(".search-wrap")) searchDD.style.display = "none";
  }});

  // Inspector HUD
  const inspector = document.getElementById("inspector");
  function selectNode(idx, flyTo = false) {{
    selectedIdx = idx;
    if (idx === null) {{
      inspector.classList.remove("open");
      edgeCacheDirty = true;
      return;
    }}
    const n = nodes[idx];
    const cm = commById[n.comm];
    document.getElementById("ins-name").textContent = n.name;
    const col = nodeColor(n);
    document.getElementById("ins-badges").innerHTML =
      `<span class="ins-badge" style="border-color:${{col}};color:${{col}};">● ${{cm.name}}</span>` +
      (n.staple ? `<span class="ins-badge" style="border-color:#F59E0B;color:#F59E0B;">★ Temel Malzeme (Staple)</span>` : "");

    document.getElementById("ins-grid").innerHTML = `
      <div class="ins-kpi"><div class="k">Derece (k)</div><div class="v">${{n.deg.toLocaleString("tr-TR")}}</div></div>
      <div class="ins-kpi"><div class="k">Ağırlıklı Derece</div><div class="v">${{n.wdeg.toFixed(1)}}</div></div>
      <div class="ins-kpi"><div class="k">Arasındalık</div><div class="v">${{n.betw.toFixed(4)}}</div></div>
      <div class="ins-kpi"><div class="k">Kümeleme</div><div class="v">${{n.clust.toFixed(3)}}</div></div>
    `;

    const topNbrs = n.nbrs.slice(0, 10);
    document.getElementById("ins-nbrs").innerHTML = topNbrs.map(([ni, w]) => {{
      const nb = nodes[ni];
      return `<div class="nbr-item" data-idx="${{ni}}">
        <span><span class="search-dot" style="background:${{nodeColor(nb)}}"></span>${{nb.name}}</span>
        <span class="nbr-w">+${{w.toFixed(2)}}</span>
      </div>`;
    }}).join("");
    document.querySelectorAll("#ins-nbrs .nbr-item").forEach(el => {{
      el.addEventListener("click", () => {{
        stopTour();
        selectNode(Number(el.dataset.idx), true);
      }});
    }});

    inspector.classList.add("open");
    if (flyTo) {{
      targetCamX = n.tx;
      targetCamY = n.ty;
      targetCamZoom = Math.max(targetCamZoom, 3.2);
    }}
    edgeCacheDirty = true;
  }}
  document.getElementById("ins-close").addEventListener("click", () => selectNode(null));
  document.getElementById("ins-path-from").addEventListener("click", () => {{
    if (selectedIdx !== null) {{
      document.getElementById("path-src").value = nodes[selectedIdx].name;
      document.getElementById("path-panel").classList.add("open");
      document.getElementById("btn-path").classList.add("active");
    }}
  }});

  // Shortest-Path BFS on ALL 56,941 edges!
  function runShortestPath(srcName, dstName, zoomFrame = true) {{
    const s = nameToIdx.get(srcName.trim().toLowerCase());
    const t = nameToIdx.get(dstName.trim().toLowerCase());
    const stEl = document.getElementById("path-status");
    if (s === undefined || t === undefined) {{
      stEl.textContent = "Malzeme graf içinde bulunamadı!";
      stEl.style.display = "inline-block";
      return false;
    }}
    if (s === t) {{
      pathNodes = [s];
      pathEdgePairs = new Set();
      stEl.textContent = "0 adım (aynı düğüm)";
      stEl.style.display = "inline-block";
      return true;
    }}
    // BFS over full G_proj
    const prev = new Int32Array(N).fill(-1);
    const vis = new Uint8Array(N);
    const q = [s];
    vis[s] = 1;
    let found = false;
    for (let head = 0; head < q.length; head++) {{
      const cur = q[head];
      const nbrs = nodes[cur].nbrs;
      for (let k = 0; k < nbrs.length; k++) {{
        const nxt = nbrs[k][0];
        if (!vis[nxt]) {{
          vis[nxt] = 1;
          prev[nxt] = cur;
          if (nxt === t) {{ found = true; break; }}
          q.push(nxt);
        }}
      }}
      if (found) break;
    }}
    if (!found) {{
      stEl.textContent = "Yol bulunamadı";
      stEl.style.display = "inline-block";
      return false;
    }}
    const chain = [];
    for (let cur = t; cur !== -1; cur = prev[cur]) chain.push(cur);
    chain.reverse();
    pathNodes = chain;
    pathEdgePairs = new Set();
    for (let i = 0; i < chain.length - 1; i++) {{
      const a = Math.min(chain[i], chain[i + 1]);
      const b = Math.max(chain[i], chain[i + 1]);
      pathEdgePairs.add(a + "_" + b);
    }}
    stEl.textContent = `${{chain.length - 1}} adım: ${{chain.map(i => nodes[i].name).join(" → ")}}`;
    stEl.style.display = "inline-block";
    if (zoomFrame) {{
      let minX = 10, maxX = -10, minY = 10, maxY = -10;
      chain.forEach(i => {{
        minX = Math.min(minX, nodes[i].tx); maxX = Math.max(maxX, nodes[i].tx);
        minY = Math.min(minY, nodes[i].ty); maxY = Math.max(maxY, nodes[i].ty);
      }});
      targetCamX = (minX + maxX) * 0.5;
      targetCamY = (minY + maxY) * 0.5;
      const span = Math.max(maxX - minX, maxY - minY, 0.25);
      targetCamZoom = Math.max(1.2, Math.min(4.2, 1.35 / span));
    }}
    edgeCacheDirty = true;
    return true;
  }}

  document.getElementById("btn-path").addEventListener("click", () => {{
    stopTour();
    const p = document.getElementById("path-panel");
    const open = p.classList.toggle("open");
    document.getElementById("btn-path").classList.toggle("active", open);
  }});
  document.getElementById("btn-run-path").addEventListener("click", () => {{
    stopTour();
    runShortestPath(document.getElementById("path-src").value, document.getElementById("path-dst").value, true);
  }});
  document.getElementById("btn-clear-path").addEventListener("click", () => {{
    pathNodes = [];
    pathEdgePairs.clear();
    document.getElementById("path-status").style.display = "none";
    edgeCacheDirty = true;
  }});

  // Cinematic Auto-Tour
  let tourTimer = null;
  let tourStep = 0;
  const tourBanner = document.getElementById("tour-banner");
  const btnTour = document.getElementById("btn-tour");

  const TOUR_STOPS = [
    () => {{
      setMode("galaxy"); selectNode(null); pathNodes = []; pathEdgePairs.clear(); activeComm = null; updateCommPills();
      targetCamX = 0; targetCamY = 0; targetCamZoom = 1.02;
      return "1/6 · Tam FlavorGraph Evreni: 2.675 malzeme düğümü · 56.941 PPMI kenarı (tek bağlı bileşen)";
    }},
    () => {{
      setMode("louvain"); targetCamX = 0; targetCamY = 0; targetCamZoom = 1.04;
      return "2/6 · Denetimsiz Louvain Galaksileri (Q = 0,4624) — 6 ana dünya lezzet ailesi kendiliğinden ayrışır";
    }},
    () => {{
      setMode("radial");
      const sIdx = nameToIdx.get("soy sauce") ?? 1;
      selectNode(sIdx, false);
      targetCamX = nodes[sIdx].tx; targetCamY = nodes[sIdx].ty; targetCamZoom = 2.85;
      return "3/6 · Mutfaklar Arası Köprü: soy sauce (arasındalık #2) Asya ile Batı mutfaklarını bağlar";
    }},
    () => {{
      setMode("galaxy");
      const bIdx = nameToIdx.get("butter") ?? 7;
      selectNode(bIdx, false);
      targetCamX = nodes[bIdx].tx; targetCamY = nodes[bIdx].ty; targetCamZoom = 3.4;
      return "4/6 · Tamamlayıcı Tuzağı Odağı: butter etrafında un/yumurta/şeker yüksek PPMI ile kümelenir";
    }},
    () => {{
      selectNode(null);
      runShortestPath("turmeric", "parmesan cheese", true);
      return "5/6 · Küçük Dünya Kanıtı (L = 2,26 adım): Hint zerdeçalı ile İtalyan parmesanı yalnızca 2–3 adımda bağlanır!";
    }},
    () => {{
      pathNodes = []; pathEdgePairs.clear();
      setMode("bipartite");
      targetCamX = 0; targetCamY = 0; targetCamZoom = 1.0;
      return "6/6 · İki Parçalı Evren (G_bi): 20 dünya mutfağı ve tarifler, 2.675 kanonik malzemeye bağlanır";
    }},
  ];

  function startTour() {{
    stopTour();
    tourStep = 0;
    btnTour.classList.add("tour-on");
    btnTour.textContent = "⏹ Turu Durdur";
    tourBanner.classList.add("show");
    const runStep = () => {{
      tourBanner.textContent = TOUR_STOPS[tourStep]();
      tourStep = (tourStep + 1) % TOUR_STOPS.length;
    }};
    runStep();
    tourTimer = setInterval(runStep, 4600);
  }}
  function stopTour() {{
    if (tourTimer) {{ clearInterval(tourTimer); tourTimer = null; }}
    btnTour.classList.remove("tour-on");
    btnTour.textContent = "🎬 Otomatik Tur";
    tourBanner.classList.remove("show");
  }}
  btnTour.addEventListener("click", () => {{ if (tourTimer) stopTour(); else startTour(); }});

  // Buttons & Sliders
  document.querySelectorAll("#mode-group .btn").forEach(b => {{
    b.addEventListener("click", () => {{ stopTour(); setMode(b.dataset.mode); }});
  }});
  document.getElementById("btn-anim").addEventListener("click", e => {{
    animateOn = !animateOn;
    e.currentTarget.classList.toggle("active", animateOn);
  }});
  document.getElementById("btn-theme").addEventListener("click", e => {{
    isLight = !isLight;
    document.body.classList.toggle("light", isLight);
    e.currentTarget.textContent = isLight ? "🌌 Uzay Modu" : "☀️ Projeksiyon";
    updateCommPills();
    if (selectedIdx !== null) selectNode(selectedIdx, false);
    edgeCacheDirty = true;
  }});

  const edgeSlider = document.getElementById("edge-slider");
  const edgeLabel = document.getElementById("edge-label");
  edgeSlider.max = String(TOTAL_EDGES);
  edgeSlider.addEventListener("input", () => {{
    edgeLimit = Number(edgeSlider.value);
    edgeLabel.textContent = `${{edgeLimit.toLocaleString("tr-TR")}} / ${{TOTAL_EDGES.toLocaleString("tr-TR")}}`;
    edgeCacheDirty = true;
  }});

  document.getElementById("z-in").addEventListener("click", () => {{
    stopTour(); targetCamZoom = Math.min(18, targetCamZoom * 1.45);
  }});
  document.getElementById("z-out").addEventListener("click", () => {{
    stopTour(); targetCamZoom = Math.max(0.45, targetCamZoom / 1.45);
  }});
  document.getElementById("z-reset").addEventListener("click", () => {{
    stopTour(); targetCamX = 0; targetCamY = 0; targetCamZoom = 1.0;
    activeComm = null; selectedCuisine = null; updateCommPills(); selectNode(null);
    pathNodes = []; pathEdgePairs.clear();
    document.getElementById("path-status").style.display = "none";
    edgeCacheDirty = true;
  }});

  // Hit-test node under pointer
  function findNodeAt(sx, sy) {{
    let best = null, bestD2 = Infinity;
    const pad = 6;
    for (let i = 0; i < N; i++) {{
      const n = nodes[i];
      if (activeComm !== null && n.comm !== activeComm) continue;
      const [nx, ny] = worldToScreen(n.x, n.y);
      const r = Math.max(4.5, n.radius * Math.pow(camZoom, 0.35)) + pad;
      const dx = sx - nx, dy = sy - ny;
      const d2 = dx * dx + dy * dy;
      if (d2 <= r * r && d2 < bestD2) {{ bestD2 = d2; best = i; }}
    }}
    return best;
  }}
  function findCuisineAt(sx, sy) {{
    if (mode !== "bipartite") return null;
    for (let i = 0; i < CUISINES.length; i++) {{
      const c = CUISINES[i];
      const [cx, cy] = worldToScreen(c.x, c.y);
      const dx = sx - cx, dy = sy - cy;
      if (dx * dx + dy * dy <= 22 * 22) return i;
    }}
    return null;
  }}

  // Mouse & Wheel Interactions (Smooth Zoom toward cursor + Pan + Drag Node)
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    stopTour();
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const [wxBefore, wyBefore] = screenToWorld(mx, my);
    const factor = e.deltaY < 0 ? 1.22 : (1 / 1.22);
    const nextZoom = Math.max(0.45, Math.min(18, targetCamZoom * factor));
    // Anchor zoom smoothly at cursor world coordinates
    targetCamX = wxBefore - (mx - W * 0.5) / (BASE_SCALE * nextZoom);
    targetCamY = wyBefore - (my - H * 0.5) / (BASE_SCALE * nextZoom);
    targetCamZoom = nextZoom;
  }}, {{ passive: false }});

  canvas.addEventListener("mousedown", e => {{
    stopTour();
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    pointerDownX = mx; pointerDownY = my;
    lastMouseX = mx; lastMouseY = my;
    const hit = findNodeAt(mx, my);
    if (hit !== null) {{
      dragMode = "node";
      dragNodeIdx = hit;
    }} else {{
      dragMode = "pan";
      canvas.classList.add("grabbing");
    }}
  }});

  const tooltip = document.getElementById("tooltip");
  window.addEventListener("mousemove", e => {{
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;

    if (dragMode === "pan") {{
      const dx = (mx - lastMouseX) / (BASE_SCALE * camZoom);
      const dy = (my - lastMouseY) / (BASE_SCALE * camZoom);
      camX -= dx; camY -= dy;
      targetCamX = camX; targetCamY = camY;
      lastMouseX = mx; lastMouseY = my;
      edgeCacheDirty = true;
      return;
    }}
    if (dragMode === "node" && dragNodeIdx !== null) {{
      const [wx, wy] = screenToWorld(mx, my);
      nodes[dragNodeIdx].x = wx; nodes[dragNodeIdx].y = wy;
      nodes[dragNodeIdx].tx = wx; nodes[dragNodeIdx].ty = wy;
      edgeCacheDirty = true;
      return;
    }}

    if (mx < 0 || my < 0 || mx > W || my > H) {{
      hoveredIdx = null; hoveredCuisine = null; tooltip.style.display = "none"; return;
    }}
    hoveredIdx = findNodeAt(mx, my);
    hoveredCuisine = hoveredIdx === null ? findCuisineAt(mx, my) : null;
    canvas.classList.toggle("pointer", hoveredIdx !== null || hoveredCuisine !== null);

    if (hoveredIdx !== null) {{
      const n = nodes[hoveredIdx];
      document.getElementById("tt-name").textContent = n.name + (n.staple ? " ★" : "");
      document.getElementById("tt-meta").innerHTML =
        `${{commById[n.comm].name}}<br/>Derece: <b>${{n.deg}}</b> · PPMI Gücü: <b>${{n.wdeg.toFixed(0)}}</b><br/>Arasındalık: <b>${{n.betw.toFixed(4)}}</b>`;
      tooltip.style.left = Math.min(W - 235, mx + 14) + "px";
      tooltip.style.top = Math.max(66, my - 16) + "px";
      tooltip.style.display = "block";
    }} else if (hoveredCuisine !== null) {{
      const c = CUISINES[hoveredCuisine];
      document.getElementById("tt-name").textContent = c.label + " Mutfağı";
      document.getElementById("tt-meta").innerHTML = `Eğitim tarif sayısı: <b>${{c.count.toLocaleString("tr-TR")}}</b><br/>Bipartite tarif-malzeme galaksisi`;
      tooltip.style.left = Math.min(W - 235, mx + 14) + "px";
      tooltip.style.top = Math.max(66, my - 16) + "px";
      tooltip.style.display = "block";
    }} else {{
      tooltip.style.display = "none";
    }}
  }});

  window.addEventListener("mouseup", e => {{
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const moved = Math.hypot(mx - pointerDownX, my - pointerDownY);
    if (dragMode === "node" && moved < 5 && dragNodeIdx !== null) {{
      selectedCuisine = null;
      selectNode(dragNodeIdx, false);
    }} else if (dragMode === "pan" && moved < 5 && mx >= 0 && my >= 0 && mx <= W && my <= H) {{
      const hitC = findCuisineAt(mx, my);
      if (hitC !== null) {{
        selectNode(null);
        selectedCuisine = (selectedCuisine === hitC) ? null : hitC;
        if (selectedCuisine !== null) {{
          targetCamX = CUISINES[hitC].x * 0.45;
          targetCamY = CUISINES[hitC].y * 0.45;
          targetCamZoom = Math.max(targetCamZoom, 1.55);
        }}
        edgeCacheDirty = true;
      }} else {{
        selectedCuisine = null;
        selectNode(null);
      }}
    }}
    dragMode = null; dragNodeIdx = null;
    canvas.classList.remove("grabbing");
  }});

  canvas.addEventListener("dblclick", e => {{
    stopTour();
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const hit = findNodeAt(mx, my);
    if (hit !== null) {{
      selectNode(hit, true);
    }} else {{
      const [wx, wy] = screenToWorld(mx, my);
      targetCamX = wx; targetCamY = wy;
      targetCamZoom = Math.min(16, targetCamZoom * 1.9);
    }}
  }});

  // Bake static background edges into offscreen canvas (runs only when camera/mode/slider settles!)
  function bakeEdgeCache() {{
    edgeCtx.setTransform(DPR, 0, 0, DPR, 0, 0);
    edgeCtx.clearRect(0, 0, W, H);

    const hasFocus = selectedIdx !== null || pathNodes.length > 1;
    const baseAlpha = hasFocus
      ? (isLight ? 0.045 : 0.04)
      : Math.max(0.035, Math.min(0.24, (isLight ? 0.22 : 0.19) * Math.sqrt(6000 / Math.max(edgeLimit, 1500))));

    // Bipartite mode renders cuisine -> recipe -> ingredient edges cleanly
    if (mode === "bipartite") {{
      for (let i = 0; i < RECIPES.length; i++) {{
        const rec = RECIPES[i];
        const cu = CUISINES[rec.c];
        const isHi = selectedCuisine === null || selectedCuisine === rec.c;
        const [cx, cy] = worldToScreen(cu.x, cu.y);
        const [rx, ry] = worldToScreen(rec.x, rec.y);
        edgeCtx.lineWidth = (selectedCuisine === rec.c) ? 1.4 : 0.7;
        edgeCtx.strokeStyle = isHi
          ? (selectedCuisine === rec.c ? cu.color + "AA" : (isLight ? "rgba(15,23,42,0.16)" : "rgba(148,163,184,0.18)"))
          : "rgba(148,163,184,0.03)";
        edgeCtx.beginPath();
        edgeCtx.moveTo(cx, cy);
        edgeCtx.lineTo(rx, ry);
        edgeCtx.stroke();

        edgeCtx.lineWidth = (selectedCuisine === rec.c) ? 1.05 : 0.65;
        edgeCtx.strokeStyle = isHi
          ? (selectedCuisine === rec.c ? cu.color + "66" : (isLight ? "rgba(15,118,110,0.08)" : "rgba(56,189,248,0.08)"))
          : "rgba(148,163,184,0.02)";
        for (let k = 0; k < rec.ings.length; k++) {{
          const nd = nodes[rec.ings[k]];
          const [nx, ny] = worldToScreen(nd.x, nd.y);
          edgeCtx.beginPath();
          edgeCtx.moveTo(rx, ry);
          edgeCtx.lineTo(nx, ny);
          edgeCtx.stroke();
        }}
      }}
      edgeCacheDirty = false;
      return;
    }}

    // Full G_proj edges up to edgeLimit (up to ALL 56,941!) batched by community color
    const maxArr = Math.min(edgeLimit * 3, EDGES_FLAT.length);
    const pad = 40;
    edgeCtx.lineWidth = camZoom > 2.5 ? 0.95 : 0.72;
    const intraHexAlpha = Math.round(Math.min(0.32, baseAlpha * 1.25) * 255).toString(16).padStart(2, "0");
    const buckets = {{}};
    COMMS.forEach(c => {{ buckets[c.id] = []; }});
    const crossBucket = [];

    for (let e = 0; e < maxArr; e += 3) {{
      const u = EDGES_FLAT[e];
      const v = EDGES_FLAT[e + 1];
      const nu = nodes[u], nv = nodes[v];
      if (activeComm !== null && nu.comm !== activeComm && nv.comm !== activeComm) continue;
      const x1 = W * 0.5 + (nu.x - camX) * BASE_SCALE * camZoom;
      const y1 = H * 0.5 + (nu.y - camY) * BASE_SCALE * camZoom;
      const x2 = W * 0.5 + (nv.x - camX) * BASE_SCALE * camZoom;
      const y2 = H * 0.5 + (nv.y - camY) * BASE_SCALE * camZoom;
      if ((x1 < -pad && x2 < -pad) || (x1 > W + pad && x2 > W + pad) ||
          (y1 < -pad && y2 < -pad) || (y1 > H + pad && y2 > H + pad)) continue;
      if (nu.comm === nv.comm) {{
        buckets[nu.comm].push(x1, y1, x2, y2);
      }} else {{
        crossBucket.push(x1, y1, x2, y2);
      }}
    }}

    // Draw cross-community bridge filaments first
    edgeCtx.strokeStyle = isLight
      ? `rgba(71, 85, 105, ${{(baseAlpha * 0.72).toFixed(3)}})`
      : `rgba(148, 163, 184, ${{(baseAlpha * 0.72).toFixed(3)}})`;
    edgeCtx.beginPath();
    for (let i = 0; i < crossBucket.length; i += 4) {{
      edgeCtx.moveTo(crossBucket[i], crossBucket[i + 1]);
      edgeCtx.lineTo(crossBucket[i + 2], crossBucket[i + 3]);
    }}
    edgeCtx.stroke();

    // Draw intra-community glowing colored filaments
    COMMS.forEach(c => {{
      const arr = buckets[c.id];
      if (!arr.length) return;
      edgeCtx.strokeStyle = (isLight ? c.light : c.dark) + intraHexAlpha;
      edgeCtx.beginPath();
      for (let i = 0; i < arr.length; i += 4) {{
        edgeCtx.moveTo(arr[i], arr[i + 1]);
        edgeCtx.lineTo(arr[i + 2], arr[i + 3]);
      }}
      edgeCtx.stroke();
    }});
    edgeCacheDirty = false;
  }}

  const zoomLabel = document.getElementById("zoom-label");
  let frameTime = 0;

  // Main 60-FPS Render Loop
  function tick(ts) {{
    frameTime = ts * 0.001;

    // 1. Smooth Camera Spring Interpolation
    const camMoving =
      Math.abs(targetCamX - camX) > 1e-4 ||
      Math.abs(targetCamY - camY) > 1e-4 ||
      Math.abs(targetCamZoom - camZoom) > 1e-4;
    if (camMoving) {{
      camX += (targetCamX - camX) * 0.14;
      camY += (targetCamY - camY) * 0.14;
      camZoom += (targetCamZoom - camZoom) * 0.14;
      edgeCacheDirty = true;
    }}
    zoomLabel.textContent = camZoom.toFixed(1) + "×";

    // 2. Smooth Layout Morph Interpolation
    let morphMoving = false;
    for (let i = 0; i < N; i++) {{
      const n = nodes[i];
      if (i === dragNodeIdx) continue;
      const dx = n.tx - n.x;
      const dy = n.ty - n.y;
      if (Math.abs(dx) > 0.0005 || Math.abs(dy) > 0.0005) {{
        n.x += dx * 0.11;
        n.y += dy * 0.11;
        morphMoving = true;
      }}
    }}
    if (morphMoving || cacheSettleFrames > 0) {{
      edgeCacheDirty = true;
      if (cacheSettleFrames > 0) cacheSettleFrames--;
    }}

    // 3. Re-bake edge cache when needed (during fast pan/morph we draw a fast subset, full bake on settle!)
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    ctx.clearRect(0, 0, W, H);

    if (edgeCacheDirty && !morphMoving) {{
      bakeEdgeCache();
    }}

    if (morphMoving && mode !== "bipartite") {{
      // Lightweight dynamic edge preview during morph animation for 60 FPS fluidity
      const previewEdges = Math.min(3500 * 3, edgeLimit * 3, EDGES_FLAT.length);
      ctx.lineWidth = 0.65;
      ctx.strokeStyle = isLight ? "rgba(51,65,85,0.12)" : "rgba(148,163,184,0.12)";
      ctx.beginPath();
      for (let e = 0; e < previewEdges; e += 3) {{
        const nu = nodes[EDGES_FLAT[e]], nv = nodes[EDGES_FLAT[e + 1]];
        const [x1, y1] = worldToScreen(nu.x, nu.y);
        const [x2, y2] = worldToScreen(nv.x, nv.y);
        ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      }}
      ctx.stroke();
    }} else {{
      ctx.drawImage(edgeCache, 0, 0, W, H);
    }}

    // 4. Community Nebula Halos in Louvain / Galaxy mode
    if ((mode === "louvain" || mode === "galaxy") && !isLight) {{
      const haloAnchors = [
        [0, 0.35, 0.62], [4, 1.40, 0.62], [6, 2.45, 0.60],
        [3, 3.50, 0.60], [2, 4.55, 0.58], [5, 5.60, 0.62]
      ];
      if (mode === "louvain") {{
        haloAnchors.forEach(([cid, ang, rad]) => {{
          if (activeComm !== null && activeComm !== cid) return;
          const [hx, hy] = worldToScreen(Math.cos(ang) * rad, Math.sin(ang) * rad);
          const hr = 0.32 * BASE_SCALE * camZoom;
          const grad = ctx.createRadialGradient(hx, hy, 4, hx, hy, hr);
          grad.addColorStop(0, commById[cid].dark + "22");
          grad.addColorStop(1, commById[cid].dark + "00");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(hx, hy, hr, 0, Math.PI * 2);
          ctx.fill();
        }});
      }}
    }}

    // 5. Concentric Guide Rings in Radial Mode
    if (mode === "radial") {{
      const [cx, cy] = worldToScreen(0, 0);
      ctx.save();
      ctx.setLineDash([4, 6]);
      ctx.strokeStyle = isLight ? "rgba(15,23,42,0.12)" : "rgba(148,163,184,0.14)";
      ctx.lineWidth = 1;
      [0.22, 0.52, 0.85].forEach(r => {{
        ctx.beginPath();
        ctx.arc(cx, cy, r * BASE_SCALE * camZoom, 0, Math.PI * 2);
        ctx.stroke();
      }});
      ctx.restore();
    }}

    // 6. Selected Ego-Network Glowing Beams + Pulse Particles
    let selectedNbrSet = null;
    if (selectedIdx !== null) {{
      const sn = nodes[selectedIdx];
      selectedNbrSet = new Set([selectedIdx]);
      const [sx, sy] = worldToScreen(sn.x, sn.y);
      const showNbrs = sn.nbrs.slice(0, 36);
      const scol = nodeColor(sn);
      for (let k = 0; k < showNbrs.length; k++) {{
        const [ni, w] = showNbrs[k];
        selectedNbrSet.add(ni);
        const nb = nodes[ni];
        const [nx, ny] = worldToScreen(nb.x, nb.y);
        ctx.strokeStyle = scol + (k < 10 ? "CC" : "55");
        ctx.lineWidth = Math.max(1.0, Math.min(3.5, w * 0.7));
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(nx, ny);
        ctx.stroke();

        // Flowing pulse particle from selected node -> top 14 neighbors
        if (animateOn && k < 14) {{
          const pt = (frameTime * (0.45 + w * 0.08) + k * 0.17) % 1.0;
          const px = sx + (nx - sx) * pt;
          const py = sy + (ny - sy) * pt;
          ctx.fillStyle = isLight ? "#0F172A" : "#FFFFFF";
          ctx.beginPath();
          ctx.arc(px, py, 2.6, 0, Math.PI * 2);
          ctx.fill();
        }}
      }}
    }}

    // 7. Ambient Flowing Energy Particles across top PPMI highways
    if (animateOn && selectedIdx === null && pathNodes.length < 2 && mode !== "bipartite") {{
      for (let i = 0; i < particles.length; i++) {{
        const p = particles[i];
        p.t += p.speed;
        if (p.t >= 1.0) {{
          p.t = 0;
          const eIdx = Math.floor(Math.random() * Math.min(TOTAL_EDGES, Math.max(1200, edgeLimit / 3))) * 3;
          p.u = EDGES_FLAT[eIdx];
          p.v = EDGES_FLAT[eIdx + 1];
        }}
        const nu = nodes[p.u], nv = nodes[p.v];
        if (activeComm !== null && nu.comm !== activeComm && nv.comm !== activeComm) continue;
        const [x1, y1] = worldToScreen(nu.x, nu.y);
        const [x2, y2] = worldToScreen(nv.x, nv.y);
        const px = x1 + (x2 - x1) * p.t;
        const py = y1 + (y2 - y1) * p.t;
        if (px < -10 || px > W + 10 || py < -10 || py > H + 10) continue;
        ctx.fillStyle = isLight ? nodeColor(nu) + "CC" : "#FFFFFFCC";
        ctx.beginPath();
        ctx.arc(px, py, 1.9, 0, Math.PI * 2);
        ctx.fill();
      }}
    }}

    // 8. Animated Small-World Shortest-Path Laser Beams
    const pathSet = new Set(pathNodes);
    if (pathNodes.length > 1) {{
      for (let i = 0; i < pathNodes.length - 1; i++) {{
        const a = nodes[pathNodes[i]], b = nodes[pathNodes[i + 1]];
        const [x1, y1] = worldToScreen(a.x, a.y);
        const [x2, y2] = worldToScreen(b.x, b.y);
        ctx.save();
        ctx.strokeStyle = "#F59E0B";
        ctx.shadowColor = "#F59E0B";
        ctx.shadowBlur = 12;
        ctx.lineWidth = 4.2;
        ctx.beginPath();
        ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.restore();

        if (animateOn) {{
          const pt = (frameTime * 0.9 - i * 0.25) % 1.0;
          const t = pt < 0 ? pt + 1 : pt;
          const px = x1 + (x2 - x1) * t;
          const py = y1 + (y2 - y1) * t;
          ctx.fillStyle = "#FFFFFF";
          ctx.beginPath();
          ctx.arc(px, py, 4.4, 0, Math.PI * 2);
          ctx.fill();
        }}
      }}
    }}

    // 9. Bipartite Recipe & 20 Cuisine Nodes (in Bipartite Mode)
    let cuisineIngSet = null;
    if (mode === "bipartite") {{
      if (selectedCuisine !== null) cuisineIngSet = new Set();
      for (let i = 0; i < RECIPES.length; i++) {{
        const rec = RECIPES[i];
        const cu = CUISINES[rec.c];
        const dimRec = selectedCuisine !== null && selectedCuisine !== rec.c;
        const [rx, ry] = worldToScreen(rec.x, rec.y);
        ctx.fillStyle = dimRec ? (cu.color + "18") : (cu.color + "CC");
        const sz = (selectedCuisine === rec.c) ? 6.0 : 4.6;
        ctx.fillRect(rx - sz * 0.5, ry - sz * 0.5, sz, sz);
        if (selectedCuisine === rec.c) {{
          for (let k = 0; k < rec.ings.length; k++) cuisineIngSet.add(rec.ings[k]);
          if (animateOn && i % 2 === 0) {{
            const [cx, cy] = worldToScreen(cu.x, cu.y);
            const pt = (frameTime * 0.75 + i * 0.13) % 1.0;
            ctx.fillStyle = "#FFFFFF";
            ctx.beginPath();
            ctx.arc(cx + (rx - cx) * pt, cy + (ry - cy) * pt, 2.2, 0, Math.PI * 2);
            ctx.fill();
          }}
        }}
      }}
      for (let i = 0; i < CUISINES.length; i++) {{
        const cu = CUISINES[i];
        const [cx, cy] = worldToScreen(cu.x, cu.y);
        const isSelC = selectedCuisine === i;
        const dimC = selectedCuisine !== null && !isSelC;
        const r = (7 + Math.sqrt(cu.count) * 0.13) * (isSelC ? 1.28 : 1.0);
        ctx.save();
        ctx.globalAlpha = dimC ? 0.25 : 1.0;
        ctx.fillStyle = cu.color;
        ctx.strokeStyle = isLight ? "#0F172A" : "#FFFFFF";
        ctx.lineWidth = isSelC ? 2.6 : 1.6;
        ctx.beginPath();
        ctx.moveTo(cx, cy - r); ctx.lineTo(cx + r, cy);
        ctx.lineTo(cx, cy + r); ctx.lineTo(cx - r, cy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();

        ctx.globalAlpha = dimC ? 0.35 : 1.0;
        ctx.font = (isSelC ? "800 13px" : "700 11.5px") + " 'Segoe UI', sans-serif";
        ctx.fillStyle = isLight ? "#0F172A" : "#F8FAFC";
        ctx.textAlign = "center";
        ctx.fillText(cu.label, cx, cy - r - 6);
        ctx.globalAlpha = 1.0;
      }}
    }}

    // 10. Draw ALL 2,675 Ingredient Nodes (back-to-front so top hubs sit on top!)
    const breatheAmp = (animateOn && !morphMoving) ? 0.0032 : 0;
    const zoomScale = Math.pow(camZoom, 0.32);

    for (let i = N - 1; i >= 0; i--) {{
      const n = nodes[i];
      const bx = breatheAmp ? Math.sin(frameTime * 1.1 + n.phase) * breatheAmp : 0;
      const by = breatheAmp ? Math.cos(frameTime * 0.9 + n.phase) * breatheAmp : 0;
      const [sx, sy] = worldToScreen(n.x + bx, n.y + by);
      if (sx < -25 || sx > W + 25 || sy < -25 || sy > H + 25) continue;

      let dimmed = false;
      if (activeComm !== null && n.comm !== activeComm) dimmed = true;
      if (selectedNbrSet !== null && !selectedNbrSet.has(i)) dimmed = true;
      if (pathSet.size > 0 && !pathSet.has(i)) dimmed = true;
      if (cuisineIngSet !== null && !cuisineIngSet.has(i)) dimmed = true;

      const r = n.radius * zoomScale * (i === selectedIdx || i === hoveredIdx ? 1.32 : 1.0);
      const col = nodeColor(n);

      // Pulsing ripple ring on top 5 bridges, selected node, or shortest-path nodes
      if (animateOn && !dimmed && (i === selectedIdx || pathSet.has(i) || (i < 5 && selectedIdx === null && pathSet.size === 0))) {{
        const pulse = (frameTime * 0.8 + i * 0.31) % 1.0;
        ctx.strokeStyle = pathSet.has(i) ? `rgba(245,158,11,${{(1 - pulse) * 0.85}})` : col + Math.round((1 - pulse) * 160).toString(16).padStart(2, "0");
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(sx, sy, r + pulse * 14, 0, Math.PI * 2);
        ctx.stroke();
      }}

      ctx.globalAlpha = dimmed ? 0.13 : (n.deg > 40 ? 0.96 : 0.84);
      ctx.fillStyle = pathSet.has(i) ? "#F59E0B" : col;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fill();

      if (!dimmed && (i < 22 || i === selectedIdx || i === hoveredIdx || pathSet.has(i))) {{
        ctx.strokeStyle = isLight ? "#0F172A" : "#FFFFFF";
        ctx.lineWidth = (i === selectedIdx || pathSet.has(i)) ? 2.2 : 1.0;
        ctx.stroke();
      }}
    }}
    ctx.globalAlpha = 1.0;

    // 11. Semantic Zoom Labels (fade in smoothly as you zoom closer!)
    const maxLabels = camZoom < 1.35 ? 24 : (camZoom < 2.4 ? 85 : (camZoom < 4.5 ? 260 : 900));
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    const placedBoxes = [];

    function drawLabel(n, forceBig = false) {{
      const [sx, sy] = worldToScreen(n.x, n.y);
      if (sx < 24 || sx > W - 24 || sy < 68 || sy > H - 48) return;
      const r = n.radius * zoomScale;
      const fs = forceBig ? 13 : (n.idx < 15 ? 12 : 10.8);
      ctx.font = `${{forceBig || n.idx < 18 ? 800 : 600}} ${{fs}}px 'Segoe UI', sans-serif`;
      const tw = ctx.measureText(n.name).width + 8;
      const lx = sx - tw * 0.5, ly = sy - r - 3 - fs;
      if (!forceBig) {{
        for (let b = 0; b < placedBoxes.length; b++) {{
          const bx = placedBoxes[b];
          if (lx < bx[2] && lx + tw > bx[0] && ly < bx[3] && ly + fs + 4 > bx[1]) return;
        }}
      }}
      placedBoxes.push([lx, ly, lx + tw, ly + fs + 4]);
      // Crisp text halo
      ctx.lineWidth = 3.2;
      ctx.strokeStyle = isLight ? "rgba(255,255,255,0.92)" : "rgba(7,13,25,0.88)";
      ctx.strokeText(n.name, sx, sy - r - 3);
      ctx.fillStyle = forceBig ? (isLight ? "#0F172A" : "#FFFFFF") : (isLight ? "#0F172A" : "#E2E8F0");
      ctx.fillText(n.name, sx, sy - r - 3);
    }}

    // Always draw priority labels first (path, selected, hovered, top neighbors)
    pathNodes.forEach(i => drawLabel(nodes[i], true));
    if (selectedIdx !== null) {{
      drawLabel(nodes[selectedIdx], true);
      nodes[selectedIdx].nbrs.slice(0, 14).forEach(([ni]) => drawLabel(nodes[ni], false));
    }}
    if (hoveredIdx !== null && hoveredIdx !== selectedIdx) drawLabel(nodes[hoveredIdx], true);

    if (selectedIdx === null && pathNodes.length === 0) {{
      const lim = Math.min(N, maxLabels);
      for (let i = 0; i < lim; i++) {{
        if (activeComm !== null && nodes[i].comm !== activeComm) continue;
        drawLabel(nodes[i], false);
      }}
    }}

    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""


def render_full_graph_explorer_tab() -> None:
    """Renders the dedicated Interactive Animated Full-Graph Explorer tab in Streamlit."""
    st.header("Interactive Full Graph Explorer (All 2,675 Nodes & 56,941 Edges)")
    st.write(
        "Explore the **entire** FlavorGraph network live with smooth cursor-centered **Zoom In / Zoom Out**, "
        "**Pan**, **Node Dragging**, animated **Layout Morphing**, glowing **PPMI Signal Pulses**, "
        "**Cinematic Auto-Tour**, and live **Small-World Shortest-Path** calculation."
    )

    try:
        payload = prepare_full_graph_payload()
    except FileNotFoundError:
        st.warning("Graph artifacts are missing. Run `python -m src.build_graphs` and `python -m src.train_and_eval` first.")
        return

    stats = payload["stats"]
    kpis = [
        ("G_proj Ingredients", f"{stats['proj_nodes']:,}"),
        ("G_proj PPMI Edges", f"{stats['proj_edges']:,}"),
        ("G_bi Total Nodes", f"{stats['bi_nodes']:,}"),
        ("G_bi Total Edges", f"{stats['bi_edges']:,}"),
        ("Small-World Avg Path", f"{stats['avg_path']} hops (D={stats['diameter']})"),
    ]
    for col, (label, val) in zip(st.columns(5), kpis):
        col.metric(label, val)

    html_doc = build_full_graph_html(payload)
    components.html(html_doc, height=772, scrolling=False)

    st.caption(
        "İpucu: Fare tekerleği ile yakınlaşın/uzaklaşın · Sürükleyerek gezinin · "
        "Herhangi bir düğüme tıklayıp komşularını inceleyin · "
        "'🎬 Otomatik Tur' ile tüm ağ yapılarını animasyonlu sunum modunda izleyin · "
        "Sağ alttaki 'Kenarlar' kaydırıcısı ile tüm 56.941 PPMI kenarına kadar açabilirsiniz."
    )
