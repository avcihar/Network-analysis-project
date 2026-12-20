from __future__ import annotations

"""Graf Öğrenme (Node2Vec), 20 Mutfak Centroid'i ve Adamic-Adar Skorlama.

Sahip: İbrahim Gündoğmuş
Çapraz İnceleme: Harun Avcı
Girdi: artifacts/projection_pmi.pkl, artifacts/clean_train.json
Çıktı: artifacts/node2vec.kv, artifacts/cuisine_centroids.json
"""

import json
import pickle
import random
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import svds

from src.config import (
    ARTIFACTS_DIR,
    CLEAN_TRAIN_PATH,
    CUISINE_CENTROIDS_PATH,
    DEFAULT_RANDOM_STATE,
    NODE2VEC_KV_PATH,
    PROJECTION_PMI_PATH,
)
from src.contracts import ATTR_WEIGHT, CUISINES, validate_cuisine_centroids


def _biased_random_walks(
    g_proj: nx.Graph,
    num_walks: int = 20,
    walk_length: int = 12,
    p: float = 1.0,
    q: float = 0.5,
    seed: int = DEFAULT_RANDOM_STATE,
) -> list[list[str]]:
    rng = random.Random(seed)
    nodes = list(g_proj.nodes())

    # Komşu listeleri ve ağırlıklarını döngü öncesi önbellekle (~5x hızlanma)
    adj_nbrs: dict[str, list[str]] = {}
    adj_weights: dict[str, list[float]] = {}
    adj_sets: dict[str, set[str]] = {}
    for u in nodes:
        nbrs = list(g_proj.neighbors(u))
        adj_nbrs[u] = nbrs
        adj_weights[u] = [float(g_proj[u][n].get(ATTR_WEIGHT, 1.0)) for n in nbrs]
        adj_sets[u] = set(nbrs)

    inv_p = 1.0 / p
    inv_q = 1.0 / q
    walks: list[list[str]] = []

    for _ in range(num_walks):
        rng.shuffle(nodes)
        for start in nodes:
            walk = [start]
            while len(walk) < walk_length:
                curr = walk[-1]
                nbrs = adj_nbrs[curr]
                if not nbrs:
                    break
                base_w = adj_weights[curr]
                if len(walk) == 1:
                    weights = base_w
                else:
                    prev = walk[-2]
                    prev_set = adj_sets[prev]
                    weights = [
                        (w * inv_p) if n == prev else (w if n in prev_set else w * inv_q)
                        for n, w in zip(nbrs, base_w)
                    ]
                walk.append(rng.choices(nbrs, weights=weights, k=1)[0])
            walks.append(walk)
    return walks


def train_node2vec(
    g_proj: nx.Graph,
    output_path: Path,
    dimensions: int = 64,
    window_size: int = 5,
) -> dict[str, np.ndarray]:
    """Malzeme projeksiyon grafı üzerinde Node2Vec embedding modelini eğitir ve kaydeder."""
    nodes = sorted(g_proj.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    v_size = len(nodes)

    walks = _biased_random_walks(g_proj)
    pair_counts: Counter[tuple[int, int]] = Counter()
    word_counts: Counter[int] = Counter()

    for walk in walks:
        idxs = [node_to_idx[n] for n in walk]
        for pos, u in enumerate(idxs):
            word_counts[u] += 1
            start = max(0, pos - window_size)
            end = min(len(idxs), pos + window_size + 1)
            for ctx in range(start, end):
                if ctx != pos:
                    pair_counts[(u, idxs[ctx])] += 1

    total_pairs = sum(pair_counts.values())
    ppmi = lil_matrix((v_size, v_size), dtype=np.float32)
    for (u, v), cnt in pair_counts.items():
        val = np.log((cnt * total_pairs) / (word_counts[u] * word_counts[v] + 1e-9))
        if val > 0.0:
            ppmi[u, v] = float(val)

    k = min(dimensions, v_size - 2)
    u_mat, s_vals, _ = svds(ppmi.tocsr(), k=k, random_state=DEFAULT_RANDOM_STATE)
    embeddings = (u_mat * np.sqrt(s_vals)).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = np.divide(embeddings, norms, out=np.zeros_like(embeddings), where=norms > 0)

    try:
        from gensim.models import KeyedVectors

        kv = KeyedVectors(vector_size=k)
        kv.add_vectors(nodes, embeddings)
        kv.save(str(output_path))
    except ImportError:
        with output_path.open("wb") as fh:
            pickle.dump({"nodes": nodes, "vectors": embeddings}, fh)

    return {nodes[i]: embeddings[i] for i in range(v_size)}


def compute_cuisine_centroids(recipes: list[dict], embeddings: dict[str, np.ndarray]) -> dict[str, list[float]]:
    """20 mutfak sınıfı için ortalama Node2Vec centroid vektörlerini hesaplar."""
    dim = len(next(iter(embeddings.values()))) if embeddings else 64
    cuisine_vecs: dict[str, list[np.ndarray]] = {c: [] for c in CUISINES}

    for recipe in recipes:
        c = recipe["cuisine"]
        ings = [ing for ing in recipe["ingredients"] if ing in embeddings]
        if c in cuisine_vecs and ings:
            cuisine_vecs[c].append(np.mean([embeddings[ing] for ing in ings], axis=0))

    centroids: dict[str, list[float]] = {}
    for c in CUISINES:
        vecs = cuisine_vecs[c]
        if vecs:
            mean_vec = np.mean(vecs, axis=0)
            norm = float(np.linalg.norm(mean_vec))
            centroids[c] = (mean_vec / norm if norm > 0 else mean_vec).tolist()
        else:
            centroids[c] = [0.0] * dim
    return centroids


def compute_adamic_adar_scores(g_proj: nx.Graph, ebunch=None) -> list[tuple[str, str, float]]:
    """Malzeme çiftleri için Adamic-Adar bağlantı tahmin skorlarını hesaplar."""
    return [(str(u), str(v), float(score)) for u, v, score in nx.adamic_adar_index(g_proj, ebunch=ebunch)]


def main() -> None:
    """Node2Vec eğitimini ve mutfak centroid hesaplamasını çalıştırıp doğrular."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with PROJECTION_PMI_PATH.open("rb") as fh:
        g_proj: nx.Graph = pickle.load(fh)
    with CLEAN_TRAIN_PATH.open("r", encoding="utf-8") as fh:
        train_recipes: list[dict] = json.load(fh)

    embeddings = train_node2vec(g_proj, NODE2VEC_KV_PATH)
    centroids = compute_cuisine_centroids(train_recipes, embeddings)

    errors = validate_cuisine_centroids(centroids)
    if errors:
        raise ValueError(f"cuisine_centroids.json kontrat doğrulamasından geçemedi: {errors[:5]}")

    with CUISINE_CENTROIDS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(centroids, fh, ensure_ascii=False, indent=2)

    print(f"Node2Vec ({len(embeddings)} düğüm) ve {len(centroids)} mutfak centroid'i kaydedildi.")


if __name__ == "__main__":
    main()
