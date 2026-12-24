from __future__ import annotations

"""Projector-ready interactive Plotly graph and chart builders for Streamlit.

All visual components use a crisp white canvas (#FFFFFF), high-saturation
palettes, thick readable edges (opacity >= 0.55), and dark labels (#0F172A)
designed for classroom/projector legibility.
"""

import json
import math
import pickle
import random
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from src.config import (
    BIPARTITE_GRAPH_PATH,
    CORE_SUBGRAPH_PATH,
    CUISINE_CENTROIDS_PATH,
    NODE2VEC_KV_PATH,
    PROJECTION_PMI_PATH,
    RECIPE_SETS_PATH,
)
from src.contracts import ATTR_WEIGHT, BI_NODE_TYPE_KEY, NODE_TYPE_INGREDIENT

# High-saturation, projector-safe palette (no pale pastels)
CUISINE_PALETTE: list[str] = [
    "#D94626",  # Vermilion Red
    "#0D9488",  # Deep Teal
    "#7C3AED",  # Vivid Violet
    "#D97706",  # Rich Amber
    "#DB2777",  # Magenta
    "#059669",  # Emerald
]

COMMUNITY_PALETTE: list[str] = [
    "#2563EB",  # Royal Blue
    "#D97706",  # Rich Amber
    "#059669",  # Emerald
    "#D94626",  # Vermilion Red
    "#7C3AED",  # Vivid Violet
    "#0D9488",  # Deep Teal
    "#DB2777",  # Magenta
]

BRIDGE_COLOR: str = "#2563EB"
INGREDIENT_COLOR: str = "#334155"
MISSING_COLOR: str = "#64748B"
TEXT_COLOR: str = "#0F172A"
EDGE_COLOR: str = "rgba(51, 65, 85, 0.62)"

PLOTLY_CONFIG: dict[str, object] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

SHOWCASE_PRESETS: dict[str, list[str]] = {
    "Italian + Mexican + Chinese Bridge Demo": ["italian", "mexican", "chinese"],
    "Mediterranean + Indian + French Spice Demo": ["greek", "indian", "french"],
    "East Asian + Thai + Southern US Demo": ["japanese", "thai", "southern_us"],
}


def load_overview_artifacts() -> dict:
    """Loads graph summaries and lightweight structures for the Overview tab."""
    with BIPARTITE_GRAPH_PATH.open("rb") as fh:
        g_bi: nx.Graph = pickle.load(fh)
    with PROJECTION_PMI_PATH.open("rb") as fh:
        g_proj: nx.Graph = pickle.load(fh)
    with RECIPE_SETS_PATH.open("rb") as fh:
        recipe_sets: dict = pickle.load(fh)

    bi_ingredients = sum(
        1 for _, d in g_bi.nodes(data=True) if d.get(BI_NODE_TYPE_KEY) == NODE_TYPE_INGREDIENT
    )
    cuisines = sorted({entry["cuisine"] for entry in recipe_sets.values()})
    return {
        "total_recipes": len(recipe_sets),
        "canonical_ingredients": bi_ingredients,
        "bipartite_edges": g_bi.number_of_edges(),
        "projection_nodes": g_proj.number_of_nodes(),
        "projection_edges": g_proj.number_of_edges(),
        "num_cuisines": len(cuisines),
        "cuisines": cuisines,
        "g_proj": g_proj,
        "recipe_sets": recipe_sets,
    }


def select_showcase_recipes(
    recipe_sets: dict,
    g_proj: nx.Graph,
    selected_cuisines: list[str],
    n_recipes: int = 4,
    seed: int = 42,
) -> tuple[list[dict], list[str], set[str]]:
    """Picks 4-5 compact representative recipes across chosen cuisines with clear bridges."""
    rng = random.Random(seed)
    cuisines = [c for c in selected_cuisines if c] or ["italian", "mexican", "chinese"]
    bridge_anchors = {"garlic", "onion", "olive oil", "tomato", "salt", "soy sauce", "ginger", "butter"}

    by_cuisine: dict[str, list[tuple[int, dict]]] = {c: [] for c in cuisines}
    for rid, entry in recipe_sets.items():
        c = entry["cuisine"]
        if c not in by_cuisine:
            continue
        ings = [i for i in entry["ingredients"] if i in g_proj]
        if 4 <= len(ings) <= 7:
            by_cuisine[c].append((rid, {"recipe_id": rid, "cuisine": c, "ingredients": sorted(ings)}))

    picked: list[dict] = []
    used_ids: set[int] = set()
    # Pick at least 1 recipe per cuisine, preferring recipes sharing anchor ingredients
    for idx in range(n_recipes):
        c = cuisines[idx % len(cuisines)]
        pool = [item for rid, item in by_cuisine.get(c, []) if rid not in used_ids]
        if not pool:
            continue
        scored = [
            (len(set(item["ingredients"]) & bridge_anchors), rng.random(), item)
            for item in pool
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        # Sample from top 25 candidates so Resample gives fresh yet high-bridge examples
        top_slice = [item for _, _, item in scored[:25]]
        choice = rng.choice(top_slice)
        picked.append(choice)
        used_ids.add(choice["recipe_id"])

    # Identify ingredients used across >= 2 distinct cuisines (true cross-cuisine bridges)
    ing_cuisines: dict[str, set[str]] = {}
    all_ings_counter: Counter[str] = Counter()
    for rec in picked:
        for ing in rec["ingredients"]:
            ing_cuisines.setdefault(ing, set()).add(rec["cuisine"])
            all_ings_counter[ing] += 1

    bridges = {ing for ing, cset in ing_cuisines.items() if len(cset) >= 2}
    # Order ingredients cleanly: bridges first, then by recipe grouping
    ordered_ings = sorted(
        all_ings_counter.keys(),
        key=lambda ing: (0 if ing in bridges else 1, -all_ings_counter[ing], ing),
    )[:24]
    kept_set = set(ordered_ings)
    trimmed_recipes = [
        {
            "recipe_id": r["recipe_id"],
            "cuisine": r["cuisine"],
            "ingredients": [i for i in r["ingredients"] if i in kept_set],
        }
        for r in picked
    ]
    return trimmed_recipes, ordered_ings, bridges & kept_set


def _base_graph_layout(title: str, height: int = 520) -> dict:
    return {
        "title": {
            "text": f"<b>{title}</b>",
            "font": {"size": 17, "color": TEXT_COLOR},
            "x": 0.02,
        },
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "showlegend": False,
        "hovermode": "closest",
        "margin": {"l": 20, "r": 20, "t": 50, "b": 20},
        "height": height,
        "xaxis": {"showgrid": False, "zeroline": False, "showticklabels": False},
        "yaxis": {"showgrid": False, "zeroline": False, "showticklabels": False},
    }


def build_bipartite_overview_figure(
    recipes: list[dict],
    ingredients: list[str],
    bridges: set[str],
    cuisine_colors: dict[str, str],
) -> go.Figure:
    """Left Overview Graph: Primary Bipartite Subgraph (Recipe <-> Ingredient | Unweighted)."""
    fig = go.Figure()
    n_rec = max(1, len(recipes))
    n_ing = max(1, len(ingredients))

    rec_pos = {
        r["recipe_id"]: (0.18, 1.0 - (idx + 0.5) / n_rec)
        for idx, r in enumerate(recipes)
    }
    ing_pos = {
        ing: (0.82, 1.0 - (idx + 0.5) / n_ing)
        for idx, ing in enumerate(ingredients)
    }

    # Regular edges vs bridge edges (high-contrast opacity >= 0.55)
    reg_x, reg_y, br_x, br_y = [], [], [], []
    for r in recipes:
        rx, ry = rec_pos[r["recipe_id"]]
        for ing in r["ingredients"]:
            if ing not in ing_pos:
                continue
            ix, iy = ing_pos[ing]
            if ing in bridges:
                br_x.extend([rx, ix, None])
                br_y.extend([ry, iy, None])
            else:
                reg_x.extend([rx, ix, None])
                reg_y.extend([ry, iy, None])

    if reg_x:
        fig.add_trace(
            go.Scatter(
                x=reg_x,
                y=reg_y,
                mode="lines",
                line={"width": 2.0, "color": "rgba(71, 85, 105, 0.58)"},
                hoverinfo="none",
            )
        )
    if br_x:
        fig.add_trace(
            go.Scatter(
                x=br_x,
                y=br_y,
                mode="lines",
                line={"width": 3.0, "color": "rgba(37, 99, 235, 0.78)"},
                hoverinfo="none",
            )
        )

    # Recipe nodes (left column, square markers colored by cuisine)
    fig.add_trace(
        go.Scatter(
            x=[rec_pos[r["recipe_id"]][0] for r in recipes],
            y=[rec_pos[r["recipe_id"]][1] for r in recipes],
            mode="markers+text",
            marker={
                "symbol": "square",
                "size": 24,
                "color": [cuisine_colors.get(r["cuisine"], "#D94626") for r in recipes],
                "line": {"width": 2.2, "color": TEXT_COLOR},
            },
            text=[
                f"<b>#{r['recipe_id']}</b><br>{r['cuisine'].replace('_', ' ').title()}"
                for r in recipes
            ],
            textposition="middle left",
            textfont={"size": 12, "color": TEXT_COLOR},
            hovertext=[
                f"Recipe #{r['recipe_id']} ({r['cuisine']})<br>Ingredients: {', '.join(r['ingredients'])}"
                for r in recipes
            ],
            hoverinfo="text",
        )
    )

    # Ingredient nodes (right column, circle markers; bridges highlighted in #2563EB)
    fig.add_trace(
        go.Scatter(
            x=[ing_pos[i][0] for i in ingredients],
            y=[ing_pos[i][1] for i in ingredients],
            mode="markers+text",
            marker={
                "symbol": "circle",
                "size": [20 if i in bridges else 15 for i in ingredients],
                "color": [BRIDGE_COLOR if i in bridges else INGREDIENT_COLOR for i in ingredients],
                "line": {"width": 2.0, "color": TEXT_COLOR},
            },
            text=[f"<b>{i}</b>" if i in bridges else i for i in ingredients],
            textposition="middle right",
            textfont={"size": 12, "color": TEXT_COLOR},
            hovertext=[
                f"Ingredient: {i}<br>Role: {'Cross-Cuisine Bridge' if i in bridges else 'Cuisine-Specific'}"
                for i in ingredients
            ],
            hoverinfo="text",
        )
    )

    layout = _base_graph_layout("A. Primary Bipartite Subgraph (Recipe ↔ Ingredient)", height=520)
    layout["xaxis"]["range"] = [-0.28, 1.32]
    layout["yaxis"]["range"] = [-0.05, 1.05]
    fig.update_layout(**layout)
    return fig


def build_projection_overview_figure(
    g_proj: nx.Graph,
    ingredients: list[str],
    bridges: set[str],
) -> go.Figure:
    """Right Overview Graph: Induced One-Mode Projection (Ingredient <-> Ingredient | PMI Weighted)."""
    sub = g_proj.subgraph([i for i in ingredients if i in g_proj]).copy()
    fig = go.Figure()

    if sub.number_of_nodes() == 0:
        fig.update_layout(**_base_graph_layout("B. Derived One-Mode Projection (PMI Weighted)", height=520))
        return fig

    pos = nx.spring_layout(sub, k=1.15 / math.sqrt(max(1, sub.number_of_nodes())), weight=ATTR_WEIGHT, seed=42)
    edges_sorted = sorted(sub.edges(data=True), key=lambda e: -float(e[2].get(ATTR_WEIGHT, 0.0)))
    max_w = max((float(d.get(ATTR_WEIGHT, 1.0)) for _, _, d in edges_sorted), default=1.0) or 1.0

    # Draw edges with width proportional to PMI weight (opacity >= 0.60)
    top_label_x, top_label_y, top_label_text = [], [], []
    for idx, (u, v, d) in enumerate(edges_sorted):
        w = float(d.get(ATTR_WEIGHT, 0.5))
        width = 1.6 + 4.4 * (w / max_w)
        is_strong = idx < 10
        color = "rgba(217, 70, 38, 0.72)" if is_strong else "rgba(71, 85, 105, 0.58)"
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={"width": width, "color": color},
                hovertext=f"{u} ↔ {v}<br>PMI Weight: {w:.2f} | Co-occurrence: {d.get('cooccurrence', '?')}",
                hoverinfo="text",
            )
        )
        if idx < 8:
            top_label_x.append((x0 + x1) / 2.0)
            top_label_y.append((y0 + y1) / 2.0)
            top_label_text.append(f"<b>{w:.1f}</b>")

    if top_label_x:
        fig.add_trace(
            go.Scatter(
                x=top_label_x,
                y=top_label_y,
                mode="text",
                text=top_label_text,
                textfont={"size": 11, "color": "#9A3412"},
                hoverinfo="none",
            )
        )

    deg = dict(sub.degree())
    max_deg = max(deg.values(), default=1) or 1
    nodes = list(sub.nodes())
    fig.add_trace(
        go.Scatter(
            x=[pos[n][0] for n in nodes],
            y=[pos[n][1] for n in nodes],
            mode="markers+text",
            marker={
                "symbol": "circle",
                "size": [18 + 18 * (deg[n] / max_deg) for n in nodes],
                "color": [BRIDGE_COLOR if n in bridges else "#0D9488" for n in nodes],
                "line": {"width": 2.2, "color": TEXT_COLOR},
            },
            text=[f"<b>{n}</b>" for n in nodes],
            textposition="top center",
            textfont={"size": 12, "color": TEXT_COLOR},
            hovertext=[
                f"{n}<br>Subgraph Degree: {deg[n]}<br>Global IDF: {sub.nodes[n].get('idf_weight', 0):.2f}"
                for n in nodes
            ],
            hoverinfo="text",
        )
    )

    layout = _base_graph_layout("B. Derived One-Mode Projection (PMI Weighted)", height=520)
    fig.update_layout(**layout)
    return fig


def build_recommendation_subgraph(
    query_ingredients: list[str],
    recommendations: list[dict],
) -> go.Figure:
    """Tab 2 Graph: Bipartite Recommendation Subgraph (Query -> Top-K Recipes -> Missing)."""
    fig = go.Figure()
    recs = recommendations[:8]
    if not query_ingredients or not recs:
        fig.update_layout(**_base_graph_layout("Bipartite Recommendation Subgraph", height=440))
        return fig

    missing_counter: Counter[str] = Counter()
    for r in recs:
        for m in r.get("missing_ingredients", []):
            missing_counter[m] += 1
    top_missing = [ing for ing, _ in missing_counter.most_common(12)]

    q_pos = {ing: (0.12, 1.0 - (i + 0.5) / len(query_ingredients)) for i, ing in enumerate(query_ingredients)}
    r_pos = {r["recipe_id"]: (0.50, 1.0 - (i + 0.5) / len(recs)) for i, r in enumerate(recs)}
    m_pos = {ing: (0.88, 1.0 - (i + 0.5) / max(1, len(top_missing))) for i, ing in enumerate(top_missing)}

    # Solid matched edges
    mx, my = [], []
    for r in recs:
        rx, ry = r_pos[r["recipe_id"]]
        for ing in r.get("matched_ingredients", []):
            if ing in q_pos:
                qx, qy = q_pos[ing]
                mx.extend([qx, rx, None])
                my.extend([qy, ry, None])
    fig.add_trace(
        go.Scatter(
            x=mx,
            y=my,
            mode="lines",
            line={"width": 3.0, "color": "rgba(217, 70, 38, 0.78)"},
            hoverinfo="none",
        )
    )

    # Dashed missing edges
    dx, dy = [], []
    for r in recs:
        rx, ry = r_pos[r["recipe_id"]]
        for ing in r.get("missing_ingredients", []):
            if ing in m_pos:
                ix, iy = m_pos[ing]
                dx.extend([rx, ix, None])
                dy.extend([ry, iy, None])
    if dx:
        fig.add_trace(
            go.Scatter(
                x=dx,
                y=dy,
                mode="lines",
                line={"width": 1.8, "dash": "dash", "color": "rgba(100, 116, 139, 0.60)"},
                hoverinfo="none",
            )
        )

    # Query ingredient nodes
    fig.add_trace(
        go.Scatter(
            x=[q_pos[i][0] for i in query_ingredients],
            y=[q_pos[i][1] for i in query_ingredients],
            mode="markers+text",
            marker={"symbol": "circle", "size": 22, "color": "#D94626", "line": {"width": 2.2, "color": TEXT_COLOR}},
            text=[f"<b>{i}</b>" for i in query_ingredients],
            textposition="middle left",
            textfont={"size": 13, "color": TEXT_COLOR},
            hovertext=[f"Input Ingredient: {i}" for i in query_ingredients],
            hoverinfo="text",
        )
    )

    # Recommended recipe nodes
    fig.add_trace(
        go.Scatter(
            x=[r_pos[r["recipe_id"]][0] for r in recs],
            y=[r_pos[r["recipe_id"]][1] for r in recs],
            mode="markers+text",
            marker={"symbol": "square", "size": 24, "color": "#0D9488", "line": {"width": 2.2, "color": TEXT_COLOR}},
            text=[f"<b>#{r['recipe_id']}</b> ({r['cuisine'].replace('_', ' ').title()})" for r in recs],
            textposition="top center",
            textfont={"size": 12, "color": TEXT_COLOR},
            hovertext=[
                f"Recipe #{r['recipe_id']} ({r['cuisine']})<br>PPR Score: {r['score']:.6e}<br>Coverage: {r['coverage_ratio']:.1%}"
                for r in recs
            ],
            hoverinfo="text",
        )
    )

    # Missing ingredient nodes
    if top_missing:
        fig.add_trace(
            go.Scatter(
                x=[m_pos[i][0] for i in top_missing],
                y=[m_pos[i][1] for i in top_missing],
                mode="markers+text",
                marker={"symbol": "diamond", "size": 15, "color": MISSING_COLOR, "line": {"width": 1.6, "color": TEXT_COLOR}},
                text=top_missing,
                textposition="middle right",
                textfont={"size": 12, "color": "#334155"},
                hovertext=[f"Missing Ingredient: {i} (in {missing_counter[i]} top recipes)" for i in top_missing],
                hoverinfo="text",
            )
        )

    layout = _base_graph_layout("Bipartite Recommendation Subgraph (Query → Top-K Recipes → Missing)", height=460)
    layout["xaxis"]["range"] = [-0.22, 1.25]
    layout["yaxis"]["range"] = [-0.06, 1.08]
    fig.update_layout(**layout)
    return fig


def build_substitution_ego_graph(
    target: str,
    context_ingredients: list[str],
    substitutes: list[dict],
) -> go.Figure:
    """Tab 3 Graph: One-Mode Substitution Ego Graph (Context -> Target -> Top Substitutes)."""
    fig = go.Figure()
    subs = substitutes[:8]
    if not target or not subs:
        fig.update_layout(**_base_graph_layout("One-Mode Substitution Ego Graph", height=440))
        return fig

    ctx = context_ingredients[:8]
    t_pos = (0.50, 0.50)
    c_pos = {c: (0.14, 1.0 - (i + 0.5) / max(1, len(ctx))) for i, c in enumerate(ctx)}
    s_pos = {s["ingredient"]: (0.86, 1.0 - (i + 0.5) / len(subs)) for i, s in enumerate(subs)}

    # Context -> Target edges
    if ctx:
        cx, cy = [], []
        for c in ctx:
            x0, y0 = c_pos[c]
            cx.extend([x0, t_pos[0], None])
            cy.extend([y0, t_pos[1], None])
        fig.add_trace(
            go.Scatter(
                x=cx,
                y=cy,
                mode="lines",
                line={"width": 2.4, "dash": "dot", "color": "rgba(13, 148, 136, 0.72)"},
                hoverinfo="none",
            )
        )

    # Target -> Substitute weighted edges with score labels
    max_s = max((float(s["score"]) for s in subs), default=1.0) or 1.0
    lbl_x, lbl_y, lbl_t = [], [], []
    for s in subs:
        sc = float(s["score"])
        sx, sy = s_pos[s["ingredient"]]
        fig.add_trace(
            go.Scatter(
                x=[t_pos[0], sx],
                y=[t_pos[1], sy],
                mode="lines",
                line={"width": 2.0 + 4.5 * (sc / max_s), "color": "rgba(37, 99, 235, 0.78)"},
                hovertext=(
                    f"{target} → {s['ingredient']}<br>"
                    f"Score: {sc:.4f} | Context PMI: {s['context_pmi']:.2f} | Penalty: {s['cooccurrence_penalty']:.3f}"
                ),
                hoverinfo="text",
            )
        )
        lbl_x.append(t_pos[0] + 0.58 * (sx - t_pos[0]))
        lbl_y.append(t_pos[1] + 0.58 * (sy - t_pos[1]) + 0.025)
        lbl_t.append(f"<b>{sc:.3f}</b>")

    fig.add_trace(
        go.Scatter(x=lbl_x, y=lbl_y, mode="text", text=lbl_t, textfont={"size": 11, "color": "#1E40AF"}, hoverinfo="none")
    )

    # Context nodes
    if ctx:
        fig.add_trace(
            go.Scatter(
                x=[c_pos[c][0] for c in ctx],
                y=[c_pos[c][1] for c in ctx],
                mode="markers+text",
                marker={"symbol": "diamond", "size": 20, "color": "#0D9488", "line": {"width": 2.0, "color": TEXT_COLOR}},
                text=[f"<b>{c}</b>" for c in ctx],
                textposition="middle left",
                textfont={"size": 13, "color": TEXT_COLOR},
                hovertext=[f"Context Ingredient: {c}" for c in ctx],
                hoverinfo="text",
            )
        )

    # Target node (center)
    fig.add_trace(
        go.Scatter(
            x=[t_pos[0]],
            y=[t_pos[1]],
            mode="markers+text",
            marker={"symbol": "circle", "size": 34, "color": "#D94626", "line": {"width": 2.8, "color": TEXT_COLOR}},
            text=[f"<b>{target}</b>"],
            textposition="bottom center",
            textfont={"size": 14, "color": TEXT_COLOR},
            hovertext=[f"Target to Replace: {target}"],
            hoverinfo="text",
        )
    )

    # Substitute nodes
    fig.add_trace(
        go.Scatter(
            x=[s_pos[s["ingredient"]][0] for s in subs],
            y=[s_pos[s["ingredient"]][1] for s in subs],
            mode="markers+text",
            marker={
                "symbol": "circle",
                "size": [20 + 14 * (float(s["score"]) / max_s) for s in subs],
                "color": BRIDGE_COLOR,
                "line": {"width": 2.2, "color": TEXT_COLOR},
            },
            text=[f"<b>{s['ingredient']}</b>" for s in subs],
            textposition="middle right",
            textfont={"size": 13, "color": TEXT_COLOR},
            hovertext=[
                f"Substitute: {s['ingredient']}<br>Score: {s['score']:.4f}<br>Context PMI: {s['context_pmi']:.2f}<br>Penalty: {s['cooccurrence_penalty']:.3f}"
                for s in subs
            ],
            hoverinfo="text",
        )
    )

    layout = _base_graph_layout("One-Mode Substitution Ego Graph (Context ↔ Target → Substitutes)", height=440)
    layout["xaxis"]["range"] = [-0.22, 1.24]
    layout["yaxis"]["range"] = [-0.06, 1.08]
    fig.update_layout(**layout)
    return fig


def build_substitution_bar_chart(substitutes: list[dict]) -> go.Figure:
    """Tab 3 Chart: Clean high-contrast horizontal bar chart of substitution scores."""
    ordered = list(reversed(substitutes))
    fig = go.Figure(
        go.Bar(
            x=[s["score"] for s in ordered],
            y=[s["ingredient"] for s in ordered],
            orientation="h",
            marker={"color": "#D94626", "line": {"color": TEXT_COLOR, "width": 1.0}},
            text=[f"<b>{s['score']:.4f}</b>" for s in ordered],
            textposition="outside",
            textfont={"size": 13, "color": TEXT_COLOR},
        )
    )
    fig.update_layout(
        title={"text": "<b>Final Substitution Scores</b>", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=380,
        margin={"l": 20, "r": 65, "t": 45, "b": 35},
        xaxis={"title": "Score", "gridcolor": "#E2E8F0", "tickfont": {"size": 12, "color": TEXT_COLOR}},
        yaxis={"tickfont": {"size": 13, "color": TEXT_COLOR}},
    )
    return fig


def build_cuisine_proximity_bar_chart(top_cuisines: list[dict]) -> go.Figure:
    """Tab 4 Chart: High-contrast horizontal grouped bar chart of 3-signal cuisine scores."""
    ordered = list(reversed(top_cuisines))
    labels = [c["cuisine"].replace("_", " ").title() for c in ordered]
    fig = go.Figure()
    series = [
        ("Combined Score", "combined_score", "#D94626"),
        ("IDF-PPR (45%)", "ppr_score", "#2563EB"),
        ("Node2Vec (40%)", "node2vec_score", "#0D9488"),
        ("Louvain (15%)", "louvain_score", "#D97706"),
    ]
    for name, key, color in series:
        if all(key in c for c in ordered):
            fig.add_trace(
                go.Bar(
                    name=name,
                    x=[c[key] for c in ordered],
                    y=labels,
                    orientation="h",
                    marker={"color": color},
                )
            )
    fig.update_layout(
        barmode="group",
        title={"text": "<b>Top Cuisines & Three-Signal Breakdown</b>", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=420,
        margin={"l": 20, "r": 25, "t": 50, "b": 40},
        legend={"orientation": "h", "y": -0.18, "font": {"size": 12, "color": TEXT_COLOR}},
        xaxis={"range": [0, 1.05], "gridcolor": "#E2E8F0", "tickfont": {"size": 12, "color": TEXT_COLOR}},
        yaxis={"tickfont": {"size": 13, "color": TEXT_COLOR}},
    )
    return fig


def build_cuisine_pca_figure(
    query_ingredients: list[str],
    predicted_cuisine: str | None,
) -> go.Figure | None:
    """Tab 4 Chart: 2D PCA projection of 20 Node2Vec cuisine centroids + queried recipe."""
    if not CUISINE_CENTROIDS_PATH.exists() or not NODE2VEC_KV_PATH.exists():
        return None
    centroids = json.loads(CUISINE_CENTROIDS_PATH.read_text(encoding="utf-8"))
    if not centroids:
        return None

    # Load Node2Vec vectors cleanly (KeyedVectors or pickle)
    try:
        from gensim.models import KeyedVectors

        kv = KeyedVectors.load(str(NODE2VEC_KV_PATH), mmap="r")
        wv = {k: np.asarray(kv[k], dtype=np.float32) for k in kv.index_to_key}
    except Exception:
        with NODE2VEC_KV_PATH.open("rb") as fh:
            payload = pickle.load(fh)
        wv = {str(n): np.asarray(v, dtype=np.float32) for n, v in zip(payload["nodes"], payload["vectors"])}

    c_names = sorted(centroids.keys())
    c_mat = np.stack([np.asarray(centroids[c], dtype=np.float32) for c in c_names])
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(c_mat)
    var_pct = pca.explained_variance_ratio_ * 100.0

    fig = go.Figure()
    colors = ["#0D9488" if c == predicted_cuisine else "#475569" for c in c_names]
    sizes = [20 if c == predicted_cuisine else 13 for c in c_names]
    fig.add_trace(
        go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers+text",
            name="Cuisine Centroids",
            marker={"size": sizes, "color": colors, "line": {"width": 1.8, "color": TEXT_COLOR}},
            text=[f"<b>{c.replace('_', ' ').title()}</b>" if c == predicted_cuisine else c.replace("_", " ").title() for c in c_names],
            textposition="top center",
            textfont={"size": 12, "color": TEXT_COLOR},
        )
    )

    emb_ings = [i for i in query_ingredients if i in wv]
    if emb_ings:
        q_vec = np.mean([wv[i] for i in emb_ings], axis=0)
        q_vec = q_vec / (float(np.linalg.norm(q_vec)) + 1e-9)
        q_xy = pca.transform(q_vec.reshape(1, -1))[0]
        fig.add_trace(
            go.Scatter(
                x=[q_xy[0]],
                y=[q_xy[1]],
                mode="markers+text",
                name="Queried Recipe",
                marker={"symbol": "star", "size": 26, "color": "#D94626", "line": {"width": 2.2, "color": TEXT_COLOR}},
                text=["<b>★ Queried Recipe</b>"],
                textposition="bottom center",
                textfont={"size": 13, "color": "#D94626"},
            )
        )

    fig.update_layout(
        title={"text": "<b>2D PCA of 20 Node2Vec Cuisine Centroids & Recipe Position</b>", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=440,
        margin={"l": 20, "r": 20, "t": 50, "b": 40},
        legend={"orientation": "h", "y": -0.15, "font": {"size": 12, "color": TEXT_COLOR}},
        xaxis={"title": f"PC1 ({var_pct[0]:.1f}% var)", "gridcolor": "#E2E8F0", "tickfont": {"color": TEXT_COLOR}},
        yaxis={"title": f"PC2 ({var_pct[1]:.1f}% var)", "gridcolor": "#E2E8F0", "tickfont": {"color": TEXT_COLOR}},
    )
    return fig


def build_core_subgraph_figure(
    core_path: Path,
    community_names: dict[str, str],
    top_n: int = 75,
    size_by: str = "betweenness_centrality",
) -> go.Figure:
    """Tab 6 Interactive Core Subgraph from core_subgraph.graphml colored by Louvain community."""
    g_core = nx.read_graphml(core_path)
    ranked_nodes = sorted(
        g_core.nodes(data=True),
        key=lambda item: -float(item[1].get(size_by, 0.0)),
    )[:top_n]
    sub = g_core.subgraph([n for n, _ in ranked_nodes]).copy()

    pos = nx.spring_layout(sub, k=0.9 / math.sqrt(max(1, sub.number_of_nodes())), weight="weight", seed=42)
    fig = go.Figure()

    # Keep top 220 strongest edges for projector legibility
    edges = sorted(sub.edges(data=True), key=lambda e: -float(e[2].get("weight", 0.0)))[:220]
    ex, ey = [], []
    for u, v, _ in edges:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        ex.extend([x0, x1, None])
        ey.extend([y0, y1, None])
    fig.add_trace(
        go.Scatter(
            x=ex,
            y=ey,
            mode="lines",
            line={"width": 1.3, "color": "rgba(71, 85, 105, 0.55)"},
            hoverinfo="none",
            showlegend=False,
        )
    )

    # Group nodes by community for crisp interactive legend
    max_metric = max((float(sub.nodes[n].get(size_by, 0.0)) for n in sub.nodes()), default=1.0) or 1.0
    label_cutoff = sorted(
        (float(sub.nodes[n].get(size_by, 0.0)) for n in sub.nodes()), reverse=True
    )[min(18, max(0, sub.number_of_nodes() - 1))]

    by_comm: dict[int, list[str]] = {}
    for n, d in sub.nodes(data=True):
        cid = int(d.get("community_id", 0))
        by_comm.setdefault(cid, []).append(n)

    for cid in sorted(by_comm):
        members = by_comm[cid]
        color = COMMUNITY_PALETTE[cid % len(COMMUNITY_PALETTE)]
        cname = community_names.get(str(cid), f"Community {cid}")
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in members],
                y=[pos[n][1] for n in members],
                mode="markers+text",
                name=cname,
                marker={
                    "size": [14 + 24 * (float(sub.nodes[n].get(size_by, 0.0)) / max_metric) for n in members],
                    "color": color,
                    "line": {"width": 1.6, "color": TEXT_COLOR},
                },
                text=[
                    f"<b>{n}</b>" if float(sub.nodes[n].get(size_by, 0.0)) >= label_cutoff else ""
                    for n in members
                ],
                textposition="top center",
                textfont={"size": 11, "color": TEXT_COLOR},
                hovertext=[
                    f"<b>{n}</b><br>Community: {cname}<br>Degree: {sub.nodes[n].get('degree')}<br>"
                    f"Weighted Degree: {float(sub.nodes[n].get('weighted_degree', 0)):.1f}<br>"
                    f"Betweenness: {float(sub.nodes[n].get('betweenness_centrality', 0)):.4f}"
                    for n in members
                ],
                hoverinfo="text",
            )
        )

    layout = _base_graph_layout(f"Interactive Top-{sub.number_of_nodes()} Core Ingredient Subgraph", height=560)
    layout["showlegend"] = True
    layout["legend"] = {"orientation": "h", "y": -0.08, "font": {"size": 12, "color": TEXT_COLOR}}
    fig.update_layout(**layout)
    return fig


def build_degree_distribution_figure(df_nodes: pd.DataFrame) -> go.Figure:
    """Tab 6 Chart: Projector-ready log-log degree distribution."""
    degrees = df_nodes["degree"]
    counts = degrees[degrees > 0].value_counts().sort_index()
    median_deg = float(degrees.median())
    fig = go.Figure(
        go.Scatter(
            x=counts.index,
            y=counts.values,
            mode="markers",
            marker={"size": 9, "color": "#2563EB", "opacity": 0.85, "line": {"width": 1, "color": TEXT_COLOR}},
            hovertemplate="Degree: %{x}<br>Ingredients: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=median_deg,
        line_dash="dash",
        line_color="#D94626",
        line_width=2.0,
        annotation_text=f"<b>Median = {median_deg:.0f}</b>",
        annotation_font={"size": 13, "color": "#D94626"},
    )
    fig.update_layout(
        title={"text": "<b>Ingredient Network Degree Distribution (Log-Log)</b>", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=390,
        margin={"l": 20, "r": 20, "t": 50, "b": 40},
        xaxis={"type": "log", "title": "Degree", "gridcolor": "#E2E8F0", "tickfont": {"color": TEXT_COLOR}},
        yaxis={"type": "log", "title": "Number of Ingredients", "gridcolor": "#E2E8F0", "tickfont": {"color": TEXT_COLOR}},
    )
    return fig


def build_top_centrality_figure(
    df_nodes: pd.DataFrame,
    column: str,
    title: str,
    color: str,
    fmt: str = "{:.4f}",
    top_n: int = 12,
) -> go.Figure:
    """Tab 6 Chart: Horizontal bar chart for Backbone (Weighted Degree) or Bridge (Betweenness)."""
    top = df_nodes.nlargest(top_n, column).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top[column],
            y=top["ingredient"],
            orientation="h",
            marker={"color": color, "line": {"color": TEXT_COLOR, "width": 0.9}},
            text=[f"<b>{fmt.format(v)}</b>" for v in top[column]],
            textposition="outside",
            textfont={"size": 12, "color": TEXT_COLOR},
        )
    )
    fig.update_layout(
        title={"text": f"<b>{title}</b>", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=410,
        margin={"l": 20, "r": 65, "t": 48, "b": 35},
        xaxis={"gridcolor": "#E2E8F0", "tickfont": {"color": TEXT_COLOR}},
        yaxis={"tickfont": {"size": 12, "color": TEXT_COLOR}},
    )
    return fig
