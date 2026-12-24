from __future__ import annotations

"""Streamlit 'Network Analytics' Tab — Projector-Ready 3-Subtab Organization.

Sahip: Beyzanur Tiril
Çapraz İnceleme: Muhammad Hamza İqbal
Girdi: artifacts/node_metrics.csv, artifacts/louvain_clusters.json,
       artifacts/core_subgraph.graphml, artifacts/eval_report.json,
       visuals/gephi/*, visuals/figures/*
Çıktı: Streamlit analitik sekmesi bileşenleri
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CORE_SUBGRAPH_PATH,
    EVAL_REPORT_PATH,
    LOUVAIN_CLUSTERS_PATH,
    NODE_METRICS_PATH,
    VISUALS_FIGURES_DIR,
    VISUALS_GEPHI_DIR,
)
from src.ui.network_viz import (
    PLOTLY_CONFIG,
    TEXT_COLOR,
    build_core_subgraph_figure,
    build_degree_distribution_figure,
    build_top_centrality_figure,
)

# Topluluk adları, louvain_clusters.json içindeki öne çıkan malzemelere bakılarak verildi.
# Louvain yeniden çalıştırılıp numaralar değişirse bu sözlük de güncellenmelidir.
COMMUNITY_NAMES = {
    "0": "Mediterranean / Italian",
    "1": "Seasoning Minicubes",
    "2": "Indian / South Asian",
    "3": "Mexican / Tex-Mex",
    "4": "Baking & Dessert",
    "5": "East & Southeast Asian",
    "6": "Cajun / Southern US",
}


@st.cache_data
def _load_json(path_str: str) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def _load_nodes(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def _build_eval_bar_chart(report: dict) -> go.Figure:
    """High-contrast light-mode bar chart for offline evaluation metrics."""
    holdout = report.get("masked_ingredient_holdout", {})
    prec = holdout.get("precision_at_k", {})
    rec = holdout.get("recall_at_k", {})
    labels = [
        "Precision@5",
        "Precision@10",
        "Recall@5",
        "Recall@10",
        "Link ROC-AUC",
        "Cuisine Accuracy",
        "Cuisine Macro-F1",
    ]
    values = [
        float(prec.get("5", 0.0)),
        float(prec.get("10", 0.0)),
        float(rec.get("5", 0.0)),
        float(rec.get("10", 0.0)),
        float(report.get("link_prediction", {}).get("roc_auc", 0.0)),
        float(report.get("cuisine_prediction", {}).get("accuracy", 0.0)),
        float(report.get("cuisine_prediction", {}).get("macro_f1", 0.0)),
    ]
    colors = ["#2563EB", "#2563EB", "#0D9488", "#0D9488", "#D97706", "#D94626", "#7C3AED"]

    fig = go.Figure(
        go.Bar(
            x=values[::-1],
            y=labels[::-1],
            orientation="h",
            marker={"color": colors[::-1], "line": {"color": TEXT_COLOR, "width": 0.9}},
            text=[f"<b>{v:.3f}</b>" for v in values[::-1]],
            textposition="outside",
            textfont={"size": 12, "color": TEXT_COLOR},
        )
    )
    fig.update_layout(
        title={"text": "<b>Offline Evaluation Benchmark Summary (85/15 Split)</b>", "font": {"size": 16, "color": TEXT_COLOR}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=360,
        margin={"l": 20, "r": 60, "t": 48, "b": 35},
        xaxis={"range": [0, 1.12], "gridcolor": "#E2E8F0", "tickfont": {"size": 12, "color": TEXT_COLOR}},
        yaxis={"tickfont": {"size": 13, "color": TEXT_COLOR}},
    )
    return fig


def _render_global_and_eval_subtab(metrics: dict, nodes: pd.DataFrame, report: dict) -> None:
    """Sub-tab 1: Global SNA Metrics & Offline Evaluation."""
    st.subheader("Global Network Topology (PMI Projection Graph)")
    avg_clustering = (
        float(nodes["clustering_coefficient"].mean())
        if "clustering_coefficient" in nodes.columns and len(nodes) > 0
        else 0.0
    )

    cards = [
        ("Ingredients", f"{metrics['num_nodes']:,}"),
        ("Connections", f"{metrics['num_edges']:,}"),
        ("Communities", metrics["num_communities"]),
        ("Modularity", f"{metrics['modularity']:.3f}"),
        ("Density", f"{metrics['density']:.4f}"),
        ("Diameter", metrics["diameter"]),
        ("Avg. shortest path", f"{metrics['avg_shortest_path']:.2f}"),
        ("Avg. clustering", f"{avg_clustering:.3f}"),
    ]
    for start in range(0, len(cards), 4):
        for column, (label, value) in zip(st.columns(4), cards[start : start + 4]):
            column.metric(label, value)

    st.divider()
    st.subheader("Offline Model Evaluation (eval_report.json)")
    holdout = report.get("masked_ingredient_holdout", {})
    prec = holdout.get("precision_at_k", {})
    rec = holdout.get("recall_at_k", {})

    row1 = (
        ("Precision@5", float(prec.get("5", 0.0))),
        ("Precision@10", float(prec.get("10", 0.0))),
        ("Recall@5", float(rec.get("5", 0.0))),
        ("Recall@10", float(rec.get("10", 0.0))),
    )
    for col, (label, val) in zip(st.columns(4), row1):
        col.metric(label, f"{val:.3f}")

    row2 = (
        ("Link ROC-AUC", float(report.get("link_prediction", {}).get("roc_auc", 0.0))),
        ("Cuisine accuracy", float(report.get("cuisine_prediction", {}).get("accuracy", 0.0))),
        ("Cuisine macro-F1", float(report.get("cuisine_prediction", {}).get("macro_f1", 0.0))),
    )
    for col, (label, val) in zip(st.columns(3), row2):
        col.metric(label, f"{val:.3f}")

    st.caption(
        "Evaluated on an 85/15 stratified split (src/eval.py): Holdout uses IDF-PPR, "
        "Link Prediction uses Adamic-Adar on G_proj, and Cuisine uses the 3-signal (PPR + Louvain + Node2Vec) model."
    )
    st.plotly_chart(_build_eval_bar_chart(report), width="stretch", config=PLOTLY_CONFIG)


def _render_communities_and_core_subtab(clusters: dict, nodes: pd.DataFrame) -> None:
    """Sub-tab 2: Louvain Communities & Interactive Top-N Core Subgraph."""
    st.subheader("Interactive Core Ingredient Subgraph (Louvain Communities)")

    if CORE_SUBGRAPH_PATH.exists():
        with st.container(border=True):
            c1, c2 = st.columns([2, 2])
            with c1:
                top_n = st.slider(
                    "Top-N Core Ingredients",
                    min_value=30,
                    max_value=150,
                    value=75,
                    step=15,
                    key="analytics_core_top_n",
                )
            with c2:
                size_by = st.radio(
                    "Size Nodes By",
                    options=["betweenness_centrality", "weighted_degree"],
                    format_func=lambda m: (
                        "Cross-Cuisine Bridges (Betweenness)"
                        if m == "betweenness_centrality"
                        else "Backbone Hubs (Weighted Degree)"
                    ),
                    horizontal=True,
                    key="analytics_core_size_by",
                )
        st.plotly_chart(
            build_core_subgraph_figure(
                CORE_SUBGRAPH_PATH,
                COMMUNITY_NAMES,
                top_n=top_n,
                size_by=size_by,
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.caption(
            "Filtered from artifacts/core_subgraph.graphml · Colored by Louvain community · "
            "Top 220 strongest PMI edges displayed for projector legibility."
        )
    else:
        st.info("Core subgraph artifact is missing. Run: python -m src.train_and_eval")

    st.subheader("Louvain Communities Breakdown")
    top_ingredients = clusters["community_top_ingredients"]
    sizes = nodes["community_id"].value_counts()

    summary_df = pd.DataFrame(
        {
            "Community": f"{COMMUNITY_NAMES.get(cid, f'Community {cid}')} (#{cid})",
            "Ingredients": int(sizes.get(int(cid), 0)),
            "Top ingredients": ", ".join(names[:6]),
        }
        for cid, names in top_ingredients.items()
    )
    st.dataframe(
        summary_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Community": st.column_config.TextColumn("Community"),
            "Ingredients": st.column_config.NumberColumn("Ingredients", format="%d"),
            "Top ingredients": st.column_config.TextColumn("Representative Ingredients"),
        },
    )

    selected = st.selectbox(
        "Explore a community",
        list(top_ingredients),
        format_func=lambda cid: COMMUNITY_NAMES.get(cid, f"Community {cid}"),
        key="analytics_community",
    )
    members = nodes[nodes["community_id"] == int(selected)]
    st.dataframe(
        members.nlargest(15, "betweenness_centrality")[
            ["ingredient", "degree", "weighted_degree", "betweenness_centrality"]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "ingredient": st.column_config.TextColumn("Ingredient"),
            "degree": st.column_config.NumberColumn("Degree", format="%d"),
            "weighted_degree": st.column_config.NumberColumn("Weighted Degree", format="%.2f"),
            "betweenness_centrality": st.column_config.NumberColumn(
                "Betweenness Centrality",
                format="%.5f",
            ),
        },
    )
    st.caption("Top 15 bridge ingredients of the selected community (by betweenness centrality).")

    gephi_images = sorted(VISUALS_GEPHI_DIR.glob("*.png"))
    if gephi_images:
        with st.expander("Gephi High-Resolution Network Maps", expanded=False):
            for image in gephi_images:
                st.image(
                    str(image),
                    caption=image.stem.replace("_", " ").capitalize(),
                    width="stretch",
                )


def _render_distributions_subtab(nodes: pd.DataFrame) -> None:
    """Sub-tab 3: Degree Distribution & Centrality Rankings."""
    st.subheader("Degree Distribution & Centrality Analysis")
    st.plotly_chart(
        build_degree_distribution_figure(nodes),
        width="stretch",
        config=PLOTLY_CONFIG,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            build_top_centrality_figure(
                nodes,
                column="weighted_degree",
                title="Top Backbone Ingredients (Weighted Degree)",
                color="#0D9488",
                fmt="{:.1f}",
                top_n=12,
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with col_right:
        st.plotly_chart(
            build_top_centrality_figure(
                nodes,
                column="betweenness_centrality",
                title="Top Cross-Cuisine Bridges (Betweenness)",
                color="#D94626",
                fmt="{:.4f}",
                top_n=12,
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    static_images = sorted(VISUALS_FIGURES_DIR.glob("*.png"))
    if static_images:
        with st.expander("Static High-Res Exports (Matplotlib PNGs)", expanded=False):
            for image in static_images:
                st.image(
                    str(image),
                    caption=image.stem.replace("_", " ").capitalize(),
                    width="stretch",
                )


def render_analytics_tab() -> None:
    """Renders Tab 6 (Network Analytics) organized into 3 clean projector sub-tabs."""
    st.header("Network Analytics & Community Structure")

    clusters = _load_json(str(LOUVAIN_CLUSTERS_PATH))
    nodes = _load_nodes(str(NODE_METRICS_PATH))
    report = _load_json(str(EVAL_REPORT_PATH))

    sub_global, sub_comm, sub_dist = st.tabs(
        [
            "Global SNA Metrics & Evaluation",
            "Louvain Communities & Core Subgraph",
            "Distributions & Centralities",
        ]
    )

    with sub_global:
        _render_global_and_eval_subtab(clusters["global_metrics"], nodes, report)

    with sub_comm:
        _render_communities_and_core_subtab(clusters, nodes)

    with sub_dist:
        _render_distributions_subtab(nodes)
