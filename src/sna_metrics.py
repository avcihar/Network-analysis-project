from __future__ import annotations

"""SNA Metrikleri, Louvain Topluluk Tespiti ve Gephi Dışa Aktarımı.

Sahip: İbrahim Gündoğmuş
Çapraz İnceleme: Harun Avcı
Girdi: artifacts/projection_pmi.pkl
Çıktı: artifacts/node_metrics.csv, artifacts/louvain_clusters.json, artifacts/core_subgraph.graphml
"""

import json
import pickle
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd

try:
    import community as community_louvain  # python-louvain
except ImportError:
    community_louvain = None

from src.config import (
    ARTIFACTS_DIR,
    CORE_SUBGRAPH_PATH,
    CORE_SUBGRAPH_TOP_N,
    DEFAULT_RANDOM_STATE,
    LOUVAIN_CLUSTERS_PATH,
    NODE_METRICS_PATH,
    PROJECTION_PMI_PATH,
)
from src.contracts import (
    ATTR_IDF_WEIGHT,
    ATTR_IS_STAPLE,
    ATTR_WEIGHT,
    NODE_METRICS_COLUMNS,
    validate_core_subgraph_graphml,
    validate_louvain_clusters,
    validate_node_metrics_csv,
)


def compute_node_metrics(g_proj: nx.Graph, communities: dict[str, int] | None = None) -> pd.DataFrame:
    """Degree, Weighted Degree, Betweenness Centrality ve Clustering Coefficient hesaplar."""
    degree = dict(g_proj.degree())
    weighted_degree = dict(g_proj.degree(weight=ATTR_WEIGHT))

    # NetworkX betweenness_centrality 'weight' parametresini mesafe (maliyet) olarak yorumlar.
    # Yüksek PPMI güçlü yakınlık gösterdiği için ters ağırlık (distance = 1 / PPMI) kullanılır.
    g_dist = nx.Graph()
    g_dist.add_nodes_from(g_proj.nodes())
    for u, v, attrs in g_proj.edges(data=True):
        w = float(attrs.get(ATTR_WEIGHT, 1.0))
        g_dist.add_edge(u, v, distance=1.0 / max(w, 1e-6))

    n_nodes = g_proj.number_of_nodes()
    k_sample = min(400, n_nodes) if n_nodes > 500 else None
    betweenness = nx.betweenness_centrality(
        g_dist,
        k=k_sample,
        weight="distance",
        normalized=True,
        seed=DEFAULT_RANDOM_STATE,
    )
    clustering = nx.clustering(g_proj, weight=ATTR_WEIGHT)

    rows = []
    for node, attrs in g_proj.nodes(data=True):
        rows.append(
            {
                "ingredient": str(node),
                "degree": int(degree.get(node, 0)),
                "weighted_degree": round(float(weighted_degree.get(node, 0.0)), 4),
                "betweenness_centrality": round(float(betweenness.get(node, 0.0)), 6),
                "clustering_coefficient": round(min(1.0, max(0.0, float(clustering.get(node, 0.0)))), 4),
                "community_id": int(communities.get(node, 0)) if communities is not None else 0,
                "idf_weight": round(float(attrs.get(ATTR_IDF_WEIGHT, 1.0)), 4),
                "is_staple": bool(attrs.get(ATTR_IS_STAPLE, False)),
            }
        )

    return pd.DataFrame(rows)[list(NODE_METRICS_COLUMNS)].sort_values(
        by="weighted_degree", ascending=False
    )


def compute_global_metrics(g_proj: nx.Graph, communities: dict[str, int] | None = None) -> dict[str, float | int]:
    """Density, Diameter ve Average Shortest Path gibi küresel ağ metriklerini hesaplar."""
    if nx.is_connected(g_proj):
        g_lcc = g_proj
    else:
        largest_cc = max(nx.connected_components(g_proj), key=len)
        g_lcc = g_proj.subgraph(largest_cc)

    if communities:
        if community_louvain is not None:
            modularity = float(community_louvain.modularity(communities, g_proj, weight=ATTR_WEIGHT))
        else:
            grouped: dict[int, set[str]] = defaultdict(set)
            for node, cid in communities.items():
                grouped[cid].add(node)
            modularity = float(
                nx.algorithms.community.modularity(g_proj, list(grouped.values()), weight=ATTR_WEIGHT)
            )
        num_communities = len(set(communities.values()))
    else:
        modularity = 0.0
        num_communities = 1

    return {
        "num_nodes": int(g_proj.number_of_nodes()),
        "num_edges": int(g_proj.number_of_edges()),
        "density": round(float(nx.density(g_proj)), 6),
        "diameter": int(nx.diameter(g_lcc)),
        "avg_shortest_path": round(float(nx.average_shortest_path_length(g_lcc)), 4),
        "modularity": round(modularity, 4),
        "num_communities": int(num_communities),
    }


def detect_louvain_communities(g_proj: nx.Graph) -> dict[str, int]:
    """Projeksiyon grafı üzerinde Louvain topluluk tespitini çalıştırır."""
    if community_louvain is not None:
        raw_partition = community_louvain.best_partition(
            g_proj, weight=ATTR_WEIGHT, random_state=DEFAULT_RANDOM_STATE
        )
        return {str(node): int(cid) for node, cid in raw_partition.items()}

    comm_sets = nx.algorithms.community.louvain_communities(
        g_proj, weight=ATTR_WEIGHT, seed=DEFAULT_RANDOM_STATE
    )
    return {
        str(node): int(cid)
        for cid, members in enumerate(comm_sets)
        for node in members
    }


def export_core_subgraph(
    g_proj: nx.Graph,
    communities: dict[str, int],
    output_path: Path,
    df_metrics: pd.DataFrame | None = None,
) -> None:
    """Gephi görselleştirmesi için çekirdek alt grafı GraphML olarak dışa aktarır."""
    if df_metrics is None:
        df_metrics = compute_node_metrics(g_proj, communities)

    top_df = df_metrics.head(CORE_SUBGRAPH_TOP_N)
    g_core = g_proj.subgraph(top_df["ingredient"].tolist()).copy()

    row_lookup = top_df.set_index("ingredient").to_dict(orient="index")
    for node in g_core.nodes():
        info = row_lookup[node]
        g_core.nodes[node]["label"] = str(node)
        g_core.nodes[node]["community_id"] = int(communities.get(node, info["community_id"]))
        g_core.nodes[node]["degree"] = int(info["degree"])
        g_core.nodes[node]["weighted_degree"] = float(info["weighted_degree"])
        g_core.nodes[node]["betweenness_centrality"] = float(info["betweenness_centrality"])
        g_core.nodes[node]["clustering_coefficient"] = float(info["clustering_coefficient"])
        g_core.nodes[node]["idf_weight"] = float(info["idf_weight"])
        g_core.nodes[node]["is_staple"] = bool(info["is_staple"])

    nx.write_graphml(g_core, output_path)


def main() -> None:
    """Tüm SNA metriklerini ve topluluk çıktılarını üretir ve kontratlarla doğrular."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with PROJECTION_PMI_PATH.open("rb") as fh:
        g_proj: nx.Graph = pickle.load(fh)

    communities = detect_louvain_communities(g_proj)
    df_metrics = compute_node_metrics(g_proj, communities)
    global_metrics = compute_global_metrics(g_proj, communities)

    df_metrics.to_csv(NODE_METRICS_PATH, index=False)

    comm_members: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for _, row in df_metrics.iterrows():
        comm_members[int(row["community_id"])].append((str(row["ingredient"]), float(row["weighted_degree"])))

    community_top_ingredients = {
        str(cid): [ing for ing, _ in sorted(members, key=lambda x: -x[1])[:15]]
        for cid, members in sorted(comm_members.items())
    }

    louvain_payload = {
        "node_to_community": communities,
        "community_top_ingredients": community_top_ingredients,
        "global_metrics": global_metrics,
    }
    with LOUVAIN_CLUSTERS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(louvain_payload, fh, ensure_ascii=False, indent=2)

    export_core_subgraph(g_proj, communities, CORE_SUBGRAPH_PATH, df_metrics=df_metrics)

    for label, errors in (
        ("node_metrics.csv", validate_node_metrics_csv(NODE_METRICS_PATH)),
        ("louvain_clusters.json", validate_louvain_clusters(louvain_payload)),
        ("core_subgraph.graphml", validate_core_subgraph_graphml(CORE_SUBGRAPH_PATH)),
    ):
        if errors:
            raise ValueError(f"{label} kontrat doğrulamasından geçemedi: {errors[:5]}")

    print(f"SNA metrikleri tamamlandı: {global_metrics}")


if __name__ == "__main__":
    main()
