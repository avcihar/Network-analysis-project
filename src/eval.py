from __future__ import annotations

"""Çevrimdışı Model Değerlendirme Paketi.

Sahip: Abdurrahman Güzel
Çapraz İnceleme: Beyzanur Tiril
Girdi: artifacts/clean_train.json, artifacts/clean_test.json (varsa projection_pmi.pkl)
Çıktı: artifacts/eval_report.json
"""

import json
import math
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.config import (
    CLEAN_TEST_PATH,
    CLEAN_TRAIN_PATH,
    DEFAULT_RANDOM_STATE,
    EVAL_REPORT_PATH,
    MIN_COOCCURRENCE_COUNT,
    MIN_PMI_WEIGHT,
    PROJECTION_PMI_PATH,
    RAW_TEST_PATH,
    RAW_TRAIN_PATH,
)
from src.contracts import EvalReportArtifact, validate_eval_report


def _stratified_split(
    recipes: list[dict],
    test_size: float = 0.15,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[list[dict], list[dict]]:
    """Mutfak dağılımını koruyarak deterministik eğitim/test ayrımı yapar."""
    rng = random.Random(random_state)
    by_cuisine: dict[str, list[dict]] = defaultdict(list)
    for rec in recipes:
        by_cuisine[str(rec["cuisine"])].append(rec)

    train_recs: list[dict] = []
    test_recs: list[dict] = []
    for cuisine in sorted(by_cuisine):
        items = list(by_cuisine[cuisine])
        rng.shuffle(items)
        n_test = max(1, int(round(len(items) * test_size))) if len(items) > 1 else 0
        test_recs.extend(items[:n_test])
        train_recs.extend(items[n_test:])
    return train_recs, test_recs


def _build_cooccurrence_stats(
    recipes: list[dict],
) -> tuple[int, Counter[str], dict[str, dict[str, int]]]:
    """Tariflerden doküman frekansı ve ikili birlikte kullanım matrisini üretir."""
    n_docs = len(recipes)
    df: Counter[str] = Counter()
    coocc: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rec in recipes:
        ings = sorted(set(rec["ingredients"]))
        for ing in ings:
            df[ing] += 1
        for i, u in enumerate(ings):
            u_map = coocc[u]
            for v in ings[i + 1 :]:
                u_map[v] += 1
                coocc[v][u] += 1
    return n_docs, df, coocc


def _build_ppmi_adjacency_from_recipes(
    recipes: list[dict],
) -> dict[str, set[str]]:
    """`projection_pmi.pkl` henüz üretilmediğinde SCHEMA.md §4.4 formülüyle
    bellek içi PPMI komşuluk grafı oluşturur.
    """
    n_docs, df, coocc = _build_cooccurrence_stats(recipes)
    adj: dict[str, set[str]] = defaultdict(set)
    for u, nbrs in coocc.items():
        df_u = df[u]
        for v, count in nbrs.items():
            if u >= v or count < MIN_COOCCURRENCE_COUNT:
                continue
            pmi = math.log2((count * n_docs) / (df_u * df[v]))
            if pmi > MIN_PMI_WEIGHT:
                adj[u].add(v)
                adj[v].add(u)
    return dict(adj)


def _extract_adjacency(g_proj) -> dict[str, set[str]]:
    """NetworkX Graph veya sözlük tabanlı komşuluk yapısını ortak forma çevirir."""
    if isinstance(g_proj, dict):
        return {str(u): set(nbrs) for u, nbrs in g_proj.items()}
    return {str(u): {str(v) for v in g_proj.neighbors(u)} for u in g_proj.nodes()}


def _roc_auc_exact(y_true: list[int], y_score: list[float]) -> float:
    """Eşit skorları (ties) ortalama sırayla işleyen tam Mann–Whitney ROC-AUC."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = sorted(range(len(y_score)), key=lambda i: y_score[i])
    ranks = [0.0] * len(y_score)
    i = 0
    while i < len(order):
        j = i
        val = y_score[order[i]]
        while j + 1 < len(order) and y_score[order[j + 1]] == val:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = sum(ranks[idx] for idx, label in enumerate(y_true) if label == 1)
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def evaluate_masked_ingredient_holdout(
    recipes: list[dict],
    k_values: tuple[int, ...] = (5, 10),
    test_size: float = 0.15,
    max_eval_recipes: int = 1500,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict:
    """Maskelenmiş malzeme holdout testi ile Precision@K ve Recall@K hesaplar.

    Veri sızıntısını önlemek için birlikte kullanım istatistikleri %85 eğitim
    ayrımından hesaplanır; %15 test tariflerinde 1–2 malzeme maskelenir ve eksik
    malzemeler kosinüs-normalize (Ochiai) birlikte kullanım skoruyla sıralanır.
    """
    train_recs, test_recs = _stratified_split(recipes, test_size=test_size, random_state=random_state)
    _, df, coocc = _build_cooccurrence_stats(train_recs)

    # Kosinüs-normalize (Ochiai) komşu tablosunu önceden oluştur
    sim_neighbors: dict[str, list[tuple[str, float]]] = {}
    for u, nbrs in coocc.items():
        sqrt_df_u = math.sqrt(df[u])
        ranked: list[tuple[str, float]] = []
        for v, count in nbrs.items():
            if count < MIN_COOCCURRENCE_COUNT:
                continue
            sim = count / (sqrt_df_u * math.sqrt(df[v]))
            ranked.append((v, sim))
        sim_neighbors[u] = ranked

    rng = random.Random(random_state)
    candidates = [r for r in test_recs if len(set(r["ingredients"])) >= 4]
    if len(candidates) > max_eval_recipes:
        candidates = rng.sample(candidates, max_eval_recipes)

    max_k = max(k_values)
    p_sums = {k: 0.0 for k in k_values}
    r_sums = {k: 0.0 for k in k_values}
    evaluated = 0

    for rec in candidates:
        ings = sorted(set(rec["ingredients"]))
        n_mask = 1 if len(ings) < 6 else 2
        masked = set(rng.sample(ings, n_mask))
        observed = [ing for ing in ings if ing not in masked]
        if not observed:
            continue

        scores: dict[str, float] = defaultdict(float)
        obs_set = set(observed)
        for obs in observed:
            for cand, sim in sim_neighbors.get(obs, ()):
                if cand not in obs_set:
                    scores[cand] += sim

        top_preds = [
            ing for ing, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:max_k]
        ]
        evaluated += 1
        for k in k_values:
            hits = len(set(top_preds[:k]) & masked)
            p_sums[k] += hits / float(k)
            r_sums[k] += hits / float(len(masked))

    if evaluated == 0:
        return {
            "precision_at_k": {str(k): 0.0 for k in k_values},
            "recall_at_k": {str(k): 0.0 for k in k_values},
        }
    return {
        "precision_at_k": {str(k): round(p_sums[k] / evaluated, 6) for k in k_values},
        "recall_at_k": {str(k): round(r_sums[k] / evaluated, 6) for k in k_values},
    }


def evaluate_link_prediction(
    g_proj,
    holdout_ratio: float = 0.10,
    max_test_edges: int = 3000,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict:
    """Adamic-Adar bağlantı tahmini (Link Prediction) protokolü ile ROC-AUC hesaplar."""
    full_adj = _extract_adjacency(g_proj)
    nodes = sorted(full_adj)
    all_edges = sorted((u, v) for u, nbrs in full_adj.items() for v in nbrs if u < v)
    if not all_edges or len(nodes) < 2:
        return {"roc_auc": 0.0, "method": "adamic_adar", "num_test_edges": 0}

    rng = random.Random(random_state)
    n_test = min(max_test_edges, max(1, int(round(len(all_edges) * holdout_ratio))))
    test_pos = rng.sample(all_edges, n_test)
    test_pos_set = set(test_pos)

    # Test kenarlarını eğitim grafından çıkar
    train_adj: dict[str, set[str]] = {u: set(nbrs) for u, nbrs in full_adj.items()}
    for u, v in test_pos:
        train_adj[u].discard(v)
        train_adj[v].discard(u)

    # Eşit sayıda negatif (var olmayan) kenar örnekle
    existing_set = set(all_edges)
    neg_pairs: list[tuple[str, str]] = []
    seen_neg: set[tuple[str, str]] = set()
    max_attempts = n_test * 20
    attempts = 0
    while len(neg_pairs) < n_test and attempts < max_attempts:
        attempts += 1
        u = nodes[rng.randrange(len(nodes))]
        v = nodes[rng.randrange(len(nodes))]
        if u == v:
            continue
        pair = (u, v) if u < v else (v, u)
        if pair in existing_set or pair in seen_neg or pair in test_pos_set:
            continue
        seen_neg.add(pair)
        neg_pairs.append(pair)

    inv_log_deg = {
        u: (1.0 / math.log(len(nbrs))) for u, nbrs in train_adj.items() if len(nbrs) >= 2
    }

    def _adamic_adar(u: str, v: str) -> float:
        nu = train_adj[u]
        nv = train_adj[v]
        if len(nu) > len(nv):
            nu, nv = nv, nu
        return sum(inv_log_deg.get(w, 0.0) for w in nu if w in nv)

    y_true: list[int] = []
    y_score: list[float] = []
    for u, v in test_pos:
        y_true.append(1)
        y_score.append(_adamic_adar(u, v))
    for u, v in neg_pairs:
        y_true.append(0)
        y_score.append(_adamic_adar(u, v))

    return {
        "roc_auc": round(_roc_auc_exact(y_true, y_score), 6),
        "method": "adamic_adar",
        "num_test_edges": len(test_pos),
    }


def evaluate_cuisine_prediction(
    recipes: list[dict],
    test_size: float = 0.15,
    random_state: int = DEFAULT_RANDOM_STATE,
    alpha: float = 0.5,
) -> dict:
    """%85/%15 tabakalı ayrımla mutfak yakınlık testi (Accuracy, Macro-F1) çalıştırır."""
    train_recs, test_recs = _stratified_split(recipes, test_size=test_size, random_state=random_state)
    cuisines = sorted({str(r["cuisine"]) for r in train_recs})
    c_to_idx = {c: i for i, c in enumerate(cuisines)}
    n_classes = len(cuisines)

    vocab: dict[str, int] = {}
    for rec in train_recs:
        for ing in rec["ingredients"]:
            if ing not in vocab:
                vocab[ing] = len(vocab)
    n_features = len(vocab)

    # Laplace düzeltmeli Multinomial Naive Bayes (log-olabilirlik matrisi)
    counts = np.full((n_classes, n_features), alpha, dtype=np.float64)
    class_docs = np.zeros(n_classes, dtype=np.float64)
    for rec in train_recs:
        ci = c_to_idx[str(rec["cuisine"])]
        class_docs[ci] += 1.0
        for ing in set(rec["ingredients"]):
            counts[ci, vocab[ing]] += 1.0

    log_priors = np.log(class_docs / class_docs.sum())
    log_likelihood = np.log(counts / counts.sum(axis=1, keepdims=True))

    tp = np.zeros(n_classes, dtype=np.int64)
    fp = np.zeros(n_classes, dtype=np.int64)
    fn = np.zeros(n_classes, dtype=np.int64)
    correct = 0

    for rec in test_recs:
        idxs = [vocab[ing] for ing in set(rec["ingredients"]) if ing in vocab]
        if idxs:
            scores = log_priors + log_likelihood[:, idxs].sum(axis=1)
        else:
            scores = log_priors
        pred = int(np.argmax(scores))
        gold = c_to_idx[str(rec["cuisine"])]
        if pred == gold:
            correct += 1
            tp[gold] += 1
        else:
            fp[pred] += 1
            fn[gold] += 1

    accuracy = correct / float(len(test_recs)) if test_recs else 0.0
    f1s: list[float] = []
    for ci in range(n_classes):
        denom = 2 * tp[ci] + fp[ci] + fn[ci]
        f1s.append((2.0 * tp[ci] / denom) if denom > 0 else 0.0)
    macro_f1 = float(sum(f1s) / n_classes) if n_classes else 0.0

    return {
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "split": f"{int(round((1.0 - test_size) * 100))}/{int(round(test_size * 100))} stratified",
    }


def _load_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    """Üç çevrimdışı değerlendirme protokolünü çalıştırıp eval_report.json yazar."""
    raw_train = _load_json(RAW_TRAIN_PATH)
    raw_test = _load_json(RAW_TEST_PATH)
    clean_train = _load_json(CLEAN_TRAIN_PATH)
    clean_test = _load_json(CLEAN_TEST_PATH)

    dataset_stats = {
        "raw_train_recipes": len(raw_train),
        "clean_train_recipes": len(clean_train),
        "raw_test_recipes": len(raw_test),
        "clean_test_recipes": len(clean_test),
        "raw_unique_ingredients": len({i for r in raw_train for i in r["ingredients"]}),
        "canonical_unique_ingredients": len({i for r in clean_train for i in r["ingredients"]}),
    }

    holdout_metrics = evaluate_masked_ingredient_holdout(clean_train)

    if PROJECTION_PMI_PATH.exists():
        with PROJECTION_PMI_PATH.open("rb") as fh:
            g_proj = pickle.load(fh)
        print(f"Link Prediction kaynağı: {PROJECTION_PMI_PATH}")
    else:
        g_proj = _build_ppmi_adjacency_from_recipes(clean_train)
        print("Bilgi: projection_pmi.pkl henüz yok; bellek içi PPMI grafı kullanıldı.")
    link_metrics = evaluate_link_prediction(g_proj)

    cuisine_metrics = evaluate_cuisine_prediction(clean_train)

    report: EvalReportArtifact = {
        "dataset_stats": dataset_stats,
        "masked_ingredient_holdout": holdout_metrics,
        "link_prediction": link_metrics,
        "cuisine_prediction": cuisine_metrics,
    }
    errors = validate_eval_report(report)
    if errors:
        raise ValueError(f"eval_report.json kontrat doğrulamasından geçemedi: {errors}")

    EVAL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_REPORT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print(f"eval_report.json yazıldı -> {EVAL_REPORT_PATH}")
    print(f"  Veri istatistikleri : {dataset_stats}")
    print(f"  Masked Holdout      : {holdout_metrics}")
    print(f"  Link Prediction     : {link_metrics}")
    print(f"  Cuisine Prediction  : {cuisine_metrics}")


if __name__ == "__main__":
    main()
