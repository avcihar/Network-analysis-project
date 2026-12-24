from __future__ import annotations

"""Çevrimdışı Model Değerlendirme Paketi (Gerçek Uygulama Modelleri).

Sahip: Abdurrahman Güzel (Faz 3 — Model Değerlendirme; BUG-005 düzeltmesi)
Çapraz İnceleme: Beyzanur Tiril
Girdi: artifacts/clean_train.json, artifacts/clean_test.json, artifacts/projection_pmi.pkl
Çıktı: artifacts/eval_report.json

Üç protokolde uygulamanın gerçek graf modellerini sızıntısız (%85/%15 tabakalı ayrım) ölçer:
  1. Masked-Ingredient Holdout (Precision@K, Recall@K) -> Gerçek IDF-PPR (G_bi)
  2. Link Prediction (ROC-AUC) -> Gerçek projection_pmi.pkl üzerinde Adamic-Adar
  3. Cuisine Prediction (Accuracy, Macro-F1) -> Gerçek 3 sinyalli model (PPR + Louvain + Node2Vec)
"""

import json
import math
import pickle
import random
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.build_graphs import (
    build_bipartite_graph,
    build_pmi_projection,
    build_recipe_sets,
    compute_idf_and_staples,
)
from src.config import (
    CLEAN_TEST_PATH,
    CLEAN_TRAIN_PATH,
    DEFAULT_RANDOM_STATE,
    EVAL_REPORT_PATH,
    PROJECTION_PMI_PATH,
    RAW_TEST_PATH,
    RAW_TRAIN_PATH,
)
from src.contracts import CUISINES, EvalReportArtifact, validate_eval_report
from src.engine import (
    _PPR_ALPHA,
    _PPR_DEGREE_NORM_EXP,
    _PPR_MAX_ITER,
    _PPR_TOL,
    _STAPLE_TELEPORT_SCALE,
    _GraphEngineState,
    _build_engine_state,
    _compute_comm_cuisine_probs,
)
from src.sna_metrics import detect_louvain_communities
from src.train_and_eval import compute_cuisine_centroids, train_node2vec


@dataclass
class _FoldModelBundle:
    """Sızıntısız %85 eğitim ayrımından kurulan gerçek graf/model demeti."""

    train_recipes: list[dict]
    test_recipes: list[dict]
    state: _GraphEngineState
    p_mat_f32: object
    ingredient_indices: np.ndarray
    ingredient_names: list[str]
    recipe_deg_scale: np.ndarray
    recipe_cuisine_idx: np.ndarray
    node_to_comm: dict[str, int]
    comm_cuisine_probs: dict[int, dict[str, float]]
    centroids_mat: np.ndarray
    wv: dict[str, np.ndarray]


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


def _fit_fold_bundle(
    recipes: list[dict],
    test_size: float = 0.15,
    random_state: int = DEFAULT_RANDOM_STATE,
    include_profile_models: bool = True,
) -> _FoldModelBundle:
    """Yalnızca %85 eğitim ayrımından G_bi, G_proj, Louvain ve Node2Vec kurar."""
    train_recs, test_recs = _stratified_split(
        recipes, test_size=test_size, random_state=random_state
    )
    idf_weights, staples = compute_idf_and_staples(train_recs)
    g_bi = build_bipartite_graph(train_recs, idf_weights, staples)
    g_proj = build_pmi_projection(train_recs, idf_weights, staples)
    recipe_sets = build_recipe_sets(train_recs)
    state = _build_engine_state(g_bi, g_proj, recipe_sets)

    ing_names = [name for name in state.idf_weights if name in state.node_to_idx]
    ing_indices = np.asarray([state.node_to_idx[name] for name in ing_names], dtype=np.int64)

    recipe_degrees = np.fromiter(
        (max(1, len(state.recipe_sets[rid]["ingredients"])) for rid in state.recipe_ids_by_pos),
        dtype=np.float64,
        count=len(state.recipe_ids_by_pos),
    )
    recipe_deg_scale = np.power(recipe_degrees, _PPR_DEGREE_NORM_EXP)

    c_to_idx = {c: i for i, c in enumerate(CUISINES)}
    recipe_cuisine_idx = np.fromiter(
        (c_to_idx[state.recipe_sets[rid]["cuisine"]] for rid in state.recipe_ids_by_pos),
        dtype=np.int64,
        count=len(state.recipe_ids_by_pos),
    )

    if include_profile_models:
        node_to_comm = detect_louvain_communities(g_proj)
        comm_cuisine_probs = _compute_comm_cuisine_probs(state, node_to_comm)
        with tempfile.TemporaryDirectory() as tmp:
            wv = train_node2vec(g_proj, Path(tmp) / "fold_n2v.kv")
        centroids = compute_cuisine_centroids(train_recs, wv)
        centroids_mat = np.stack([np.asarray(centroids[c], dtype=np.float32) for c in CUISINES])
    else:
        node_to_comm = {}
        comm_cuisine_probs = {}
        wv = {}
        centroids_mat = np.zeros((len(CUISINES), 1), dtype=np.float32)

    return _FoldModelBundle(
        train_recipes=train_recs,
        test_recipes=test_recs,
        state=state,
        p_mat_f32=state.transition_matrix.astype(np.float32),
        ingredient_indices=ing_indices,
        ingredient_names=ing_names,
        recipe_deg_scale=recipe_deg_scale,
        recipe_cuisine_idx=recipe_cuisine_idx,
        node_to_comm=node_to_comm,
        comm_cuisine_probs=comm_cuisine_probs,
        centroids_mat=centroids_mat,
        wv=wv,
    )


def _batched_idf_ppr(
    state: _GraphEngineState,
    query_lists: list[list[str]],
    max_iter: int = 15,
    p_mat_f32=None,
) -> np.ndarray:
    """`src/engine.py` ile aynı IDF-ağırlıklı PPR'ı float32 toplu SpMM ile çözer."""
    n_nodes = state.transition_matrix.shape[0]
    batch_size = len(query_lists)
    teleport = np.zeros((n_nodes, batch_size), dtype=np.float32)

    for col, q_ings in enumerate(query_lists):
        known = [ing for ing in q_ings if ing in state.idf_weights and ing in state.node_to_idx]
        if not known:
            continue
        weights = [
            state.idf_weights[ing]
            * (_STAPLE_TELEPORT_SCALE if state.is_staple.get(ing, False) else 1.0)
            for ing in known
        ]
        w_sum = sum(weights)
        for ing, w in zip(known, weights):
            teleport[state.node_to_idx[ing], col] = float(w / w_sum)

    scores = teleport.copy()
    p_mat = p_mat_f32 if p_mat_f32 is not None else state.transition_matrix.astype(np.float32)
    alpha = np.float32(_PPR_ALPHA)
    one_minus_alpha = np.float32(1.0 - _PPR_ALPHA)
    for _ in range(max_iter):
        next_scores = alpha * (p_mat @ scores) + one_minus_alpha * teleport
        max_diff = float(np.abs(next_scores - scores).sum(axis=0).max())
        scores = next_scores
        if max_diff < 1e-4:
            break
    return scores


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
    max_eval_recipes: int = 1000,
    random_state: int = DEFAULT_RANDOM_STATE,
    _bundle: _FoldModelBundle | None = None,
) -> dict:
    """Maskelenmiş malzeme holdout testi ile gerçek IDF-PPR modelinin
    Precision@K ve Recall@K skorlarını hesaplar.
    """
    bundle = _bundle or _fit_fold_bundle(
        recipes,
        test_size=test_size,
        random_state=random_state,
        include_profile_models=False,
    )
    rng = random.Random(random_state)
    candidates = [r for r in bundle.test_recipes if len(set(r["ingredients"])) >= 4]
    if len(candidates) > max_eval_recipes:
        candidates = rng.sample(candidates, max_eval_recipes)

    max_k = max(k_values)
    p_sums = {k: 0.0 for k in k_values}
    r_sums = {k: 0.0 for k in k_values}
    evaluated = 0

    observed_lists: list[list[str]] = []
    masked_sets: list[set[str]] = []
    for rec in candidates:
        ings = sorted(set(rec["ingredients"]))
        n_mask = 1 if len(ings) < 6 else 2
        masked = set(rng.sample(ings, n_mask))
        observed = [ing for ing in ings if ing not in masked]
        if observed:
            observed_lists.append(observed)
            masked_sets.append(masked)

    ing_to_local = {name: i for i, name in enumerate(bundle.ingredient_names)}
    batch_size = 128
    for start in range(0, len(observed_lists), batch_size):
        obs_batch = observed_lists[start : start + batch_size]
        mask_batch = masked_sets[start : start + batch_size]
        ppr_mat = _batched_idf_ppr(bundle.state, obs_batch, p_mat_f32=bundle.p_mat_f32)
        ing_scores_mat = ppr_mat[bundle.ingredient_indices, :]

        for col, (obs, masked) in enumerate(zip(obs_batch, mask_batch)):
            col_scores = ing_scores_mat[:, col].copy()
            for o in obs:
                idx = ing_to_local.get(o)
                if idx is not None:
                    col_scores[idx] = -1.0
            top_idx = np.argpartition(-col_scores, max_k)[:max_k]
            top_idx = top_idx[np.argsort(-col_scores[top_idx])]
            top_preds = [bundle.ingredient_names[int(i)] for i in top_idx if col_scores[int(i)] > 0.0]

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

    train_adj: dict[str, set[str]] = {u: set(nbrs) for u, nbrs in full_adj.items()}
    for u, v in test_pos:
        train_adj[u].discard(v)
        train_adj[v].discard(u)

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
    _bundle: _FoldModelBundle | None = None,
) -> dict:
    """%85/%15 tabakalı ayrımla gerçek 3 sinyalli (PPR + Louvain + Node2Vec)
    mutfak yakınlık modelinin Accuracy ve Macro-F1 skorlarını hesaplar.
    """
    bundle = _bundle or _fit_fold_bundle(
        recipes,
        test_size=test_size,
        random_state=random_state,
        include_profile_models=True,
    )
    c_to_idx = {c: i for i, c in enumerate(CUISINES)}
    n_classes = len(CUISINES)

    tp = np.zeros(n_classes, dtype=np.int64)
    fp = np.zeros(n_classes, dtype=np.int64)
    fn = np.zeros(n_classes, dtype=np.int64)
    correct = 0

    test_recs = bundle.test_recipes
    batch_size = 128
    top_k_ppr = 30
    comm_prob_vecs = {
        cid: np.asarray([cui_map.get(c, 0.0) for c in CUISINES], dtype=np.float64)
        for cid, cui_map in bundle.comm_cuisine_probs.items()
    }

    for start in range(0, len(test_recs), batch_size):
        batch = test_recs[start : start + batch_size]
        q_lists = [list(dict.fromkeys(r["ingredients"])) for r in batch]
        ppr_mat = _batched_idf_ppr(bundle.state, q_lists, p_mat_f32=bundle.p_mat_f32)
        rec_scores_mat = ppr_mat[bundle.state.recipe_indices, :] / bundle.recipe_deg_scale[:, None]

        for col, (rec, known_raw) in enumerate(zip(batch, q_lists)):
            known = [ing for ing in known_raw if ing in bundle.state.idf_weights]

            # Sinyal 1: Node2Vec Centroid Kosinüsü
            emb_ings = [i for i in known if i in bundle.wv]
            if emb_ings:
                q_vec = np.mean([bundle.wv[i] for i in emb_ings], axis=0)
                q_vec = q_vec / (float(np.linalg.norm(q_vec)) + 1e-9)
                s_n2v = np.maximum(0.0, bundle.centroids_mat @ q_vec).astype(np.float64)
            else:
                s_n2v = np.zeros(n_classes, dtype=np.float64)

            # Sinyal 2: IDF-PPR top-30 tarif toplamı
            col_rec = rec_scores_mat[:, col]
            k_eff = min(top_k_ppr, len(col_rec))
            top_pos = np.argpartition(-col_rec, k_eff - 1)[:k_eff]
            ppr_cui = np.zeros(n_classes, dtype=np.float64)
            for pos in top_pos:
                sc = float(col_rec[pos])
                if sc > 0.0:
                    ppr_cui[bundle.recipe_cuisine_idx[pos]] += sc
            max_ppr = float(ppr_cui.max())
            s_ppr = (ppr_cui / max_ppr) if max_ppr > 0.0 else ppr_cui

            # Sinyal 3: Gerçek IDF-ağırlıklı Louvain topluluk-mutfak olasılığı
            louv_cui = np.zeros(n_classes, dtype=np.float64)
            total_mass = 0.0
            for ing in known:
                cid = bundle.node_to_comm.get(ing)
                if cid is not None and cid in comm_prob_vecs:
                    w = bundle.state.idf_weights.get(ing, 1.0)
                    louv_cui += w * comm_prob_vecs[cid]
                    total_mass += w
            if total_mass > 0.0:
                louv_cui /= total_mass
            max_louv = float(louv_cui.max())
            s_louv = (louv_cui / max_louv) if max_louv > 0.0 else louv_cui

            combined = 0.45 * s_ppr + 0.40 * s_n2v + 0.15 * s_louv
            pred = int(np.argmax(combined))
            gold = c_to_idx[str(rec["cuisine"])]
            if pred == gold:
                correct += 1
                tp[gold] += 1
            else:
                fp[pred] += 1
                fn[gold] += 1

    accuracy = correct / float(len(test_recs)) if test_recs else 0.0
    f1s = [
        (2.0 * tp[ci] / denom) if (denom := 2 * tp[ci] + fp[ci] + fn[ci]) > 0 else 0.0
        for ci in range(n_classes)
    ]
    macro_f1 = float(sum(f1s) / n_classes) if n_classes else 0.0

    return {
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "split": f"{int(round((1.0 - test_size) * 100))}/{int(round(test_size * 100))} stratified (3-signal PPR+Louvain+Node2Vec)",
    }


def _load_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    """Üç çevrimdışı değerlendirme protokolünü gerçek modellerle çalıştırıp eval_report.json yazar."""
    t0 = time.perf_counter()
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

    fold_bundle = _fit_fold_bundle(clean_train, test_size=0.15, random_state=DEFAULT_RANDOM_STATE)
    holdout_metrics = evaluate_masked_ingredient_holdout(clean_train, _bundle=fold_bundle)

    with PROJECTION_PMI_PATH.open("rb") as fh:
        g_proj = pickle.load(fh)
    link_metrics = evaluate_link_prediction(g_proj)

    cuisine_metrics = evaluate_cuisine_prediction(clean_train, _bundle=fold_bundle)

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

    elapsed = time.perf_counter() - t0
    print(f"eval_report.json yazıldı ({elapsed:.1f} sn) -> {EVAL_REPORT_PATH}")
    print(f"  Veri istatistikleri : {dataset_stats}")
    print(f"  Masked Holdout (PPR): {holdout_metrics}")
    print(f"  Link Prediction     : {link_metrics}")
    print(f"  Cuisine (3-signal)  : {cuisine_metrics}")


if __name__ == "__main__":
    main()
