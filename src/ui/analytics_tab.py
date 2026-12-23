from __future__ import annotations

"""Streamlit 'Ağ Özeti & Topluluklar' Analitik Sekmesi.

Sahip: Beyzanur Tiril
Çapraz İnceleme: Muhammad Hamza İqbal
Girdi: artifacts/node_metrics.csv, artifacts/louvain_clusters.json,
       artifacts/eval_report.json, visuals/gephi/*, visuals/figures/*
Çıktı: Streamlit analitik sekmesi bileşenleri
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    EVAL_REPORT_PATH,
    LOUVAIN_CLUSTERS_PATH,
    NODE_METRICS_PATH,
    VISUALS_FIGURES_DIR,
    VISUALS_GEPHI_DIR,
)

# Topluluk adları, louvain_clusters.json içindeki öne çıkan malzemelere bakılarak verildi.
# Louvain yeniden çalıştırılıp numaralar değişirse bu sözlük de güncellenmelidir.
COMMUNITY_NAMES = {
    "0": "Cajun / Southern US",
    "1": "Indian",
    "2": "Mediterranean / Italian",
    "3": "East & Southeast Asian",
    "4": "Mexican",
    "5": "Baking & Dessert",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _render_network_summary(metrics: dict) -> None:
    """Küresel ağ metriklerini kartlar halinde gösterir."""
    st.subheader("Network Summary")
    cards = [
        ("Ingredients", f"{metrics['num_nodes']:,}"),
        ("Connections", f"{metrics['num_edges']:,}"),
        ("Communities", metrics["num_communities"]),
        ("Modularity", f"{metrics['modularity']:.3f}"),
        ("Density", f"{metrics['density']:.4f}"),
        ("Diameter", metrics["diameter"]),
        ("Avg. shortest path", f"{metrics['avg_shortest_path']:.2f}"),
    ]
    for start in range(0, len(cards), 4):
        for column, (label, value) in zip(st.columns(4), cards[start:start + 4]):
            column.metric(label, value)


def _render_communities(clusters: dict, nodes: pd.DataFrame) -> None:
    """Louvain topluluklarının boyutunu ve seçilen topluluğun malzemelerini gösterir."""
    st.subheader("Louvain Communities")
    top_ingredients = clusters["community_top_ingredients"]
    sizes = nodes["community_id"].value_counts()

    st.dataframe(
        pd.DataFrame(
            {
                "Community": COMMUNITY_NAMES.get(cid, f"Community {cid}"),
                "Ingredients": int(sizes.get(int(cid), 0)),
                "Top ingredients": ", ".join(names[:6]),
            }
            for cid, names in top_ingredients.items()
        ),
        hide_index=True,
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
    )
    st.caption("Top 15 bridge ingredients of the selected community (by betweenness centrality).")


def _render_evaluation(report: dict) -> None:
    """Çevrimdışı değerlendirme sonuçlarını, neyi ölçtükleriyle birlikte gösterir."""
    st.subheader("Model Evaluation")
    holdout = report["masked_ingredient_holdout"]
    cards = (
        ("Recall@10", holdout["recall_at_k"]["10"]),
        ("Link ROC-AUC", report["link_prediction"]["roc_auc"]),
        ("Cuisine accuracy", report["cuisine_prediction"]["accuracy"]),
        ("Cuisine macro-F1", report["cuisine_prediction"]["macro_f1"]),
    )
    for column, (label, value) in zip(st.columns(4), cards):
        column.metric(label, f"{value:.3f}")
    st.caption(
        "Holdout uses a co-occurrence baseline and cuisine scores use Naive Bayes "
        "(src/eval.py); they do not measure the app's PPR or 3-signal models."
    )


def _render_images(title: str, folder: Path, missing_message: str) -> None:
    """Klasördeki PNG görsellerini gösterir; görsel yoksa çökmek yerine bilgi verir."""
    st.subheader(title)
    images = sorted(folder.glob("*.png"))
    if not images:
        st.info(missing_message)
    for image in images:
        st.image(str(image), caption=image.stem.replace("_", " ").capitalize())


def render_analytics_tab() -> None:
    """Ağ özeti metriklerini, Louvain topluluklarını, değerlendirme grafiklerini
    ve Gephi görsellerini Streamlit sekmesi olarak render eder.
    """
    st.header("Network Summary & Communities")

    clusters = _load_json(LOUVAIN_CLUSTERS_PATH)
    nodes = pd.read_csv(NODE_METRICS_PATH)

    _render_network_summary(clusters["global_metrics"])
    _render_communities(clusters, nodes)
    _render_evaluation(_load_json(EVAL_REPORT_PATH))
    _render_images(
        "Charts", VISUALS_FIGURES_DIR, "No charts yet. Run: python -m scripts.visualize"
    )
    _render_images(
        "Gephi Network Maps", VISUALS_GEPHI_DIR, "No Gephi maps yet. Export PNG files to visuals/gephi/."
    )