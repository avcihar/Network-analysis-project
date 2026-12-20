from __future__ import annotations

"""Modüller Arası Kontrat Şemaları ve Otomatik Doğrulayıcılar.

Sahip: Harun Avcı (Faz 1 — Sistem Mimarisi & Kontratlar)
Sürüm: 1.0.0

Bu modül 5 kişilik ekibin `artifacts/` ve `src/engine.py` üzerinden
birbirine sorunsuz bağlanabilmesi için TypedDict tiplerini, kanonik sabitleri
ve doğrulama fonksiyonlarını tanımlar.
"""

import argparse
import csv
import json
import math
import pickle
import sys
from pathlib import Path
from typing import TypedDict

from src.config import ARTIFACTS_DIR, CONTRACT_VERSION, RECIPE_NODE_PREFIX

# ==============================================================================
# 1. Kanonik Sabitler ve Düğüm/Kenar Nitelik Anahtarları
# ==============================================================================

CUISINES: tuple[str, ...] = (
    "brazilian",
    "british",
    "cajun_creole",
    "chinese",
    "filipino",
    "french",
    "greek",
    "indian",
    "irish",
    "italian",
    "jamaican",
    "japanese",
    "korean",
    "mexican",
    "moroccan",
    "russian",
    "southern_us",
    "spanish",
    "thai",
    "vietnamese",
)
CUISINE_SET: frozenset[str] = frozenset(CUISINES)

BI_NODE_TYPE_KEY: str = "node_type"
BI_BIPARTITE_KEY: str = "bipartite"
NODE_TYPE_RECIPE: str = "recipe"
NODE_TYPE_INGREDIENT: str = "ingredient"

ATTR_CUISINE: str = "cuisine"
ATTR_IDF_WEIGHT: str = "idf_weight"
ATTR_IS_STAPLE: str = "is_staple"
ATTR_DOC_FREQ: str = "doc_freq"
ATTR_WEIGHT: str = "weight"
ATTR_COOCCURRENCE: str = "cooccurrence"
ATTR_PMI: str = "pmi"
ATTR_COMMUNITY_ID: str = "community_id"

NODE_METRICS_COLUMNS: tuple[str, ...] = (
    "ingredient",
    "degree",
    "weighted_degree",
    "betweenness_centrality",
    "clustering_coefficient",
    "community_id",
    "idf_weight",
    "is_staple",
)

CORE_SUBGRAPH_NODE_ATTRS: tuple[str, ...] = (
    "label",
    "community_id",
    "degree",
    "weighted_degree",
    "betweenness_centrality",
    "clustering_coefficient",
    "idf_weight",
    "is_staple",
)


def make_recipe_node_id(recipe_id: int) -> str:
    """Tarif kimliğini Bipartite grafı için çakışmasız düğüm adına dönüştürür."""
    if not _is_strict_int(recipe_id):
        raise TypeError(f"recipe_id tam sayı olmalı, gelen: {type(recipe_id).__name__}")
    return f"{RECIPE_NODE_PREFIX}{recipe_id}"


def parse_recipe_node_id(node_id: str) -> int:
    """Bipartite tarif düğüm adından özgün tam sayı tarif kimliğini çözer."""
    if not isinstance(node_id, str) or not node_id.startswith(RECIPE_NODE_PREFIX):
        raise ValueError(f"Geçersiz tarif düğüm kimliği: {node_id!r}")
    raw_id = node_id[len(RECIPE_NODE_PREFIX) :]
    try:
        return int(raw_id)
    except ValueError as exc:
        raise ValueError(f"Tarif düğüm kimliği tam sayı içermiyor: {node_id!r}") from exc


# ==============================================================================
# 2. TypedDict Şema Sözleşmeleri (Artifacts ve Engine Yanıtları)
# ==============================================================================


class TrainRecipe(TypedDict):
    id: int
    cuisine: str
    ingredients: list[str]


class TestRecipe(TypedDict):
    id: int
    ingredients: list[str]


class RecipeSetEntry(TypedDict):
    cuisine: str
    ingredients: set[str]


class GlobalMetrics(TypedDict):
    num_nodes: int
    num_edges: int
    density: float
    diameter: int
    avg_shortest_path: float
    modularity: float
    num_communities: int


class LouvainClustersArtifact(TypedDict):
    node_to_community: dict[str, int]
    community_top_ingredients: dict[str, list[str]]
    global_metrics: GlobalMetrics


class DatasetStats(TypedDict):
    raw_train_recipes: int
    clean_train_recipes: int
    raw_test_recipes: int
    clean_test_recipes: int
    raw_unique_ingredients: int
    canonical_unique_ingredients: int


class HoldoutMetrics(TypedDict):
    precision_at_k: dict[str, float]
    recall_at_k: dict[str, float]


class LinkPredictionMetrics(TypedDict):
    roc_auc: float
    method: str
    num_test_edges: int


class CuisinePredictionMetrics(TypedDict):
    accuracy: float
    macro_f1: float
    split: str


class EvalReportArtifact(TypedDict):
    dataset_stats: DatasetStats
    masked_ingredient_holdout: HoldoutMetrics
    link_prediction: LinkPredictionMetrics
    cuisine_prediction: CuisinePredictionMetrics


class RecommendedRecipe(TypedDict):
    recipe_id: int
    cuisine: str
    score: float
    matched_ingredients: list[str]
    missing_ingredients: list[str]
    coverage_ratio: float


class RecommendRecipesResponse(TypedDict):
    query_ingredients: list[str]
    unknown_ingredients: list[str]
    recommendations: list[RecommendedRecipe]
    warnings: list[str]


class SubstituteCandidate(TypedDict):
    ingredient: str
    score: float
    context_pmi: float
    cooccurrence_penalty: float
    structural_similarity: float
    is_staple: bool


class ContextualSubstitutesResponse(TypedDict):
    target_ingredient: str
    context_ingredients: list[str]
    unknown_ingredients: list[str]
    substitutes: list[SubstituteCandidate]
    warnings: list[str]


class CuisineSignalScore(TypedDict):
    cuisine: str
    combined_score: float
    ppr_score: float
    louvain_score: float
    node2vec_score: float


class RecipeProfileResponse(TypedDict):
    query_ingredients: list[str]
    unknown_ingredients: list[str]
    predicted_cuisine: str | None
    top_cuisines: list[CuisineSignalScore]
    dominant_communities: list[int]
    warnings: list[str]


class BlueprintIngredient(TypedDict):
    ingredient: str
    score: float
    role: str
    is_staple: bool


class RecipeBlueprintResponse(TypedDict):
    seed_ingredients: list[str]
    unknown_ingredients: list[str]
    target_cuisine: str | None
    suggested_additions: list[BlueprintIngredient]
    reference_recipes: list[RecommendedRecipe]
    warnings: list[str]


# ==============================================================================
# 3. İç Yardımcılar
# ==============================================================================


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_ingredients_list(
    ingredients: object,
    prefix: str,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(ingredients, list) or len(ingredients) == 0:
        errors.append(f"{prefix}: 'ingredients' boş olmayan bir list[str] olmalıdır.")
        return errors
    seen: set[str] = set()
    for idx, item in enumerate(ingredients):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"{prefix}.ingredients[{idx}]: boş olmayan str olmalıdır.")
            continue
        if item != item.strip():
            errors.append(f"{prefix}.ingredients[{idx}]: başta/sonda boşluk olmamalıdır ({item!r}).")
        if item in seen:
            errors.append(f"{prefix}.ingredients[{idx}]: tekrarlanan malzeme ({item!r}).")
        seen.add(item)
    return errors


# ==============================================================================
# 4. Artifact Doğrulama Fonksiyonları
# ==============================================================================


def validate_clean_train(data: object) -> list[str]:
    """`clean_train.json` veya `sample_train.json` verisini doğrular."""
    errors: list[str] = []
    if not isinstance(data, list) or len(data) == 0:
        return ["clean_train: kök yapı boş olmayan bir liste olmalıdır."]
    seen_ids: set[int] = set()
    for idx, row in enumerate(data):
        prefix = f"clean_train[{idx}]"
        if not isinstance(row, dict):
            errors.append(f"{prefix}: dict olmalıdır.")
            continue
        recipe_id = row.get("id")
        if not _is_strict_int(recipe_id):
            errors.append(f"{prefix}.id: bool olmayan int olmalıdır.")
        elif recipe_id in seen_ids:
            errors.append(f"{prefix}.id: tekrarlanan tarif kimliği ({recipe_id}).")
        else:
            seen_ids.add(recipe_id)
        cuisine = row.get("cuisine")
        if not isinstance(cuisine, str) or cuisine not in CUISINE_SET:
            errors.append(f"{prefix}.cuisine: geçerli 20 mutfaktan biri olmalıdır ({cuisine!r}).")
        errors.extend(_validate_ingredients_list(row.get("ingredients"), prefix))
    return errors


def validate_clean_test(
    data: object,
    expected_count: int | None = None,
) -> list[str]:
    """`clean_test.json` veya `sample_test.json` verisini doğrular."""
    errors: list[str] = []
    if not isinstance(data, list) or len(data) == 0:
        return ["clean_test: kök yapı boş olmayan bir liste olmalıdır."]
    if expected_count is not None and len(data) != expected_count:
        errors.append(f"clean_test: beklenen kayıt sayısı {expected_count}, gelen {len(data)}.")
    seen_ids: set[int] = set()
    for idx, row in enumerate(data):
        prefix = f"clean_test[{idx}]"
        if not isinstance(row, dict):
            errors.append(f"{prefix}: dict olmalıdır.")
            continue
        if "cuisine" in row:
            errors.append(f"{prefix}: test verisinde 'cuisine' alanı bulunmamalıdır.")
        recipe_id = row.get("id")
        if not _is_strict_int(recipe_id):
            errors.append(f"{prefix}.id: bool olmayan int olmalıdır.")
        elif recipe_id in seen_ids:
            errors.append(f"{prefix}.id: tekrarlanan tarif kimliği ({recipe_id}).")
        else:
            seen_ids.add(recipe_id)
        errors.extend(_validate_ingredients_list(row.get("ingredients"), prefix))
    return errors


def validate_bipartite_graph(g_bi: object) -> list[str]:
    """`bipartite.pkl` (`G_bi`) grafının düğüm ve kenar kontratlarını doğrular."""
    errors: list[str] = []
    if not hasattr(g_bi, "nodes") or not hasattr(g_bi, "edges"):
        return ["bipartite: NetworkX Graph arayüzüne sahip olmalıdır."]
    nodes = list(g_bi.nodes(data=True))
    if not nodes:
        return ["bipartite: graf boş olamaz."]

    node_types: dict[object, str] = {}
    for node_id, attrs in nodes:
        node_type = attrs.get(BI_NODE_TYPE_KEY)
        bipartite_val = attrs.get(BI_BIPARTITE_KEY)
        if node_type == NODE_TYPE_RECIPE:
            if bipartite_val != 0 or isinstance(bipartite_val, bool):
                errors.append(f"bipartite düğüm {node_id!r}: tarif için bipartite=0 olmalıdır.")
            try:
                parse_recipe_node_id(node_id)
            except ValueError as exc:
                errors.append(str(exc))
            cuisine = attrs.get(ATTR_CUISINE)
            if not isinstance(cuisine, str) or cuisine not in CUISINE_SET:
                errors.append(f"bipartite düğüm {node_id!r}: geçersiz cuisine ({cuisine!r}).")
            node_types[node_id] = NODE_TYPE_RECIPE
        elif node_type == NODE_TYPE_INGREDIENT:
            if bipartite_val != 1 or isinstance(bipartite_val, bool):
                errors.append(f"bipartite düğüm {node_id!r}: malzeme için bipartite=1 olmalıdır.")
            if not isinstance(node_id, str) or not node_id.strip() or node_id.startswith(RECIPE_NODE_PREFIX):
                errors.append(f"bipartite düğüm {node_id!r}: geçersiz malzeme düğüm adı.")
            idf = attrs.get(ATTR_IDF_WEIGHT)
            if not _is_finite_number(idf) or float(idf) <= 0.0:
                errors.append(f"bipartite düğüm {node_id!r}: idf_weight > 0 olmalıdır.")
            if not isinstance(attrs.get(ATTR_IS_STAPLE), bool):
                errors.append(f"bipartite düğüm {node_id!r}: is_staple bool olmalıdır.")
            doc_freq = attrs.get(ATTR_DOC_FREQ)
            if not _is_strict_int(doc_freq) or doc_freq < 1:
                errors.append(f"bipartite düğüm {node_id!r}: doc_freq >= 1 tam sayı olmalıdır.")
            node_types[node_id] = NODE_TYPE_INGREDIENT
        else:
            errors.append(f"bipartite düğüm {node_id!r}: bilinmeyen node_type ({node_type!r}).")

    for u, v, _ in g_bi.edges(data=True):
        tu = node_types.get(u)
        tv = node_types.get(v)
        if tu is None or tv is None or tu == tv:
            errors.append(f"bipartite kenar ({u!r}, {v!r}): bir tarif ile bir malzeme arasında olmalıdır.")
    return errors


def validate_projection_graph(g_proj: object) -> list[str]:
    """`projection_pmi.pkl` (`G_proj`) grafının düğüm ve PPMI kenar kontratlarını doğrular."""
    errors: list[str] = []
    if not hasattr(g_proj, "nodes") or not hasattr(g_proj, "edges"):
        return ["projection_pmi: NetworkX Graph arayüzüne sahip olmalıdır."]
    nodes = list(g_proj.nodes(data=True))
    if not nodes:
        return ["projection_pmi: graf boş olamaz."]

    for node_id, attrs in nodes:
        if not isinstance(node_id, str) or not node_id.strip() or node_id.startswith(RECIPE_NODE_PREFIX):
            errors.append(f"projection_pmi düğüm {node_id!r}: geçersiz malzeme düğüm adı.")
        idf = attrs.get(ATTR_IDF_WEIGHT)
        if not _is_finite_number(idf) or float(idf) <= 0.0:
            errors.append(f"projection_pmi düğüm {node_id!r}: idf_weight > 0 olmalıdır.")
        if not isinstance(attrs.get(ATTR_IS_STAPLE), bool):
            errors.append(f"projection_pmi düğüm {node_id!r}: is_staple bool olmalıdır.")
        doc_freq = attrs.get(ATTR_DOC_FREQ)
        if not _is_strict_int(doc_freq) or doc_freq < 1:
            errors.append(f"projection_pmi düğüm {node_id!r}: doc_freq >= 1 tam sayı olmalıdır.")

    for u, v, attrs in g_proj.edges(data=True):
        weight = attrs.get(ATTR_WEIGHT)
        if not _is_finite_number(weight) or float(weight) <= 0.0:
            errors.append(f"projection_pmi kenar ({u!r}, {v!r}): PPMI weight > 0 olmalıdır.")
        coocc = attrs.get(ATTR_COOCCURRENCE)
        if not _is_strict_int(coocc) or coocc < 1:
            errors.append(f"projection_pmi kenar ({u!r}, {v!r}): cooccurrence >= 1 tam sayı olmalıdır.")
    return errors


def validate_recipe_sets(recipe_sets: object) -> list[str]:
    """`recipe_sets.pkl` sözlüğünü doğrular."""
    errors: list[str] = []
    if not isinstance(recipe_sets, dict) or len(recipe_sets) == 0:
        return ["recipe_sets: boş olmayan bir dict olmalıdır."]
    for recipe_id, entry in recipe_sets.items():
        if not _is_strict_int(recipe_id):
            errors.append(f"recipe_sets anahtar {recipe_id!r}: bool olmayan int olmalıdır.")
            continue
        if not isinstance(entry, dict):
            errors.append(f"recipe_sets[{recipe_id}]: dict olmalıdır.")
            continue
        cuisine = entry.get("cuisine")
        if not isinstance(cuisine, str) or cuisine not in CUISINE_SET:
            errors.append(f"recipe_sets[{recipe_id}].cuisine: geçersiz mutfak ({cuisine!r}).")
        ings = entry.get("ingredients")
        if not isinstance(ings, (set, frozenset)) or len(ings) == 0:
            errors.append(f"recipe_sets[{recipe_id}].ingredients: boş olmayan set[str] olmalıdır.")
        else:
            for item in ings:
                if not isinstance(item, str) or not item.strip():
                    errors.append(f"recipe_sets[{recipe_id}]: geçersiz malzeme öğesi ({item!r}).")
    return errors


def validate_node_metrics_csv(path: Path) -> list[str]:
    """`node_metrics.csv` dosya başlıklarını, tiplerini ve değer aralıklarını doğrular."""
    if not path.exists():
        return [f"node_metrics.csv bulunamadı: {path}"]
    errors: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or tuple(reader.fieldnames) != NODE_METRICS_COLUMNS:
            return [
                f"node_metrics.csv sütunları uyumsuz. Beklenen: {list(NODE_METRICS_COLUMNS)}, gelen: {reader.fieldnames}"
            ]
        rows = list(reader)
    if not rows:
        return ["node_metrics.csv en az bir veri satırı içermelidir."]

    seen_ingredients: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        ing = row.get("ingredient", "")
        if not ing.strip():
            errors.append(f"node_metrics.csv satır {idx}: boş ingredient.")
        elif ing in seen_ingredients:
            errors.append(f"node_metrics.csv satır {idx}: tekrarlanan ingredient ({ing!r}).")
        seen_ingredients.add(ing)

        for int_col, min_val in (("degree", 0), ("community_id", 0)):
            try:
                val = int(row[int_col])
                if val < min_val:
                    errors.append(f"node_metrics.csv satır {idx}: {int_col} >= {min_val} olmalıdır.")
            except (TypeError, ValueError):
                errors.append(f"node_metrics.csv satır {idx}: {int_col} geçerli int olmalıdır.")

        for float_col in ("weighted_degree", "betweenness_centrality", "clustering_coefficient", "idf_weight"):
            try:
                fval = float(row[float_col])
                if not math.isfinite(fval):
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f"node_metrics.csv satır {idx}: {float_col} sonlu float olmalıdır.")
                continue
            if float_col == "clustering_coefficient" and not (0.0 <= fval <= 1.0):
                errors.append(f"node_metrics.csv satır {idx}: clustering_coefficient [0, 1] aralığında olmalıdır.")
            if float_col == "idf_weight" and fval <= 0.0:
                errors.append(f"node_metrics.csv satır {idx}: idf_weight > 0 olmalıdır.")

        if row.get("is_staple") not in {"True", "False"}:
            errors.append(f"node_metrics.csv satır {idx}: is_staple 'True' veya 'False' olmalıdır.")
    return errors


def validate_louvain_clusters(data: object) -> list[str]:
    """`louvain_clusters.json` yapısını ve küresel metriklerini doğrular."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["louvain_clusters: kök yapı dict olmalıdır."]
    n2c = data.get("node_to_community")
    if not isinstance(n2c, dict) or not n2c:
        errors.append("louvain_clusters.node_to_community: boş olmayan dict[str, int] olmalıdır.")
    else:
        for node, cid in n2c.items():
            if not isinstance(node, str) or not node.strip():
                errors.append(f"louvain_clusters.node_to_community: geçersiz düğüm ({node!r}).")
            if not _is_strict_int(cid) or cid < 0:
                errors.append(f"louvain_clusters.node_to_community[{node!r}]: >= 0 int olmalıdır.")

    top_ings = data.get("community_top_ingredients")
    if not isinstance(top_ings, dict):
        errors.append("louvain_clusters.community_top_ingredients: dict[str, list[str]] olmalıdır.")
    else:
        for cid_str, ings in top_ings.items():
            if not isinstance(cid_str, str) or not isinstance(ings, list):
                errors.append(f"louvain_clusters.community_top_ingredients[{cid_str!r}]: list[str] olmalıdır.")

    gm = data.get("global_metrics")
    if not isinstance(gm, dict):
        errors.append("louvain_clusters.global_metrics: dict olmalıdır.")
        return errors

    for key in ("num_nodes", "num_edges", "diameter", "num_communities"):
        val = gm.get(key)
        min_v = 1 if key in {"num_nodes", "num_communities"} else 0
        if not _is_strict_int(val) or val < min_v:
            errors.append(f"louvain_clusters.global_metrics.{key}: >= {min_v} int olmalıdır.")
    for key in ("density", "avg_shortest_path", "modularity"):
        val = gm.get(key)
        if not _is_finite_number(val):
            errors.append(f"louvain_clusters.global_metrics.{key}: sonlu float olmalıdır.")
    if _is_finite_number(gm.get("density")) and not (0.0 <= float(gm["density"]) <= 1.0):
        errors.append("louvain_clusters.global_metrics.density: [0, 1] aralığında olmalıdır.")
    if _is_finite_number(gm.get("modularity")) and not (-0.5 <= float(gm["modularity"]) <= 1.0):
        errors.append("louvain_clusters.global_metrics.modularity: [-0.5, 1.0] aralığında olmalıdır.")
    return errors


def validate_core_subgraph_graphml(path: Path) -> list[str]:
    """`core_subgraph.graphml` dosyasını NetworkX ile okuyup Gephi niteliklerini doğrular."""
    if not path.exists():
        return [f"core_subgraph.graphml bulunamadı: {path}"]
    try:
        import networkx as nx
    except ImportError:
        return ["networkx paketi kurulu olmadığı için core_subgraph.graphml doğrulanamadı."]

    errors: list[str] = []
    try:
        graph = nx.read_graphml(path)
    except Exception as exc:
        return [f"core_subgraph.graphml okunamadı: {exc}"]

    if graph.number_of_nodes() == 0:
        return ["core_subgraph.graphml boş olamaz."]

    for node_id, attrs in graph.nodes(data=True):
        for attr in CORE_SUBGRAPH_NODE_ATTRS:
            if attr not in attrs:
                errors.append(f"core_subgraph düğüm {node_id!r}: eksik nitelik '{attr}'.")
    for u, v, attrs in graph.edges(data=True):
        weight = attrs.get(ATTR_WEIGHT)
        if not _is_finite_number(weight) or float(weight) <= 0.0:
            errors.append(f"core_subgraph kenar ({u!r}, {v!r}): weight > 0 olmalıdır.")
    return errors


def validate_cuisine_centroids(data: object) -> list[str]:
    """`cuisine_centroids.json` dosyasının 20 mutfak ve ortak vektör boyutunu doğrular."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["cuisine_centroids: kök yapı dict olmalıdır."]
    keys = set(data.keys())
    if keys != CUISINE_SET:
        missing = sorted(CUISINE_SET - keys)
        extra = sorted(keys - CUISINE_SET)
        if missing:
            errors.append(f"cuisine_centroids: eksik mutfaklar: {missing}")
        if extra:
            errors.append(f"cuisine_centroids: tanınmayan mutfaklar: {extra}")

    expected_dim: int | None = None
    for cuisine, vec in data.items():
        if not isinstance(vec, list) or len(vec) == 0:
            errors.append(f"cuisine_centroids[{cuisine!r}]: boş olmayan list[float] olmalıdır.")
            continue
        if expected_dim is None:
            expected_dim = len(vec)
        elif len(vec) != expected_dim:
            errors.append(
                f"cuisine_centroids[{cuisine!r}]: boyut {len(vec)} beklenen {expected_dim} ile uyuşmuyor."
            )
        if not all(_is_finite_number(x) for x in vec):
            errors.append(f"cuisine_centroids[{cuisine!r}]: tüm elemanlar sonlu sayı olmalıdır.")
    return errors


def validate_eval_report(data: object) -> list[str]:
    """`eval_report.json` şemasını ve metrik aralıklarını doğrular."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["eval_report: kök yapı dict olmalıdır."]

    ds = data.get("dataset_stats")
    if not isinstance(ds, dict):
        errors.append("eval_report.dataset_stats: dict olmalıdır.")
    else:
        for key in (
            "raw_train_recipes",
            "clean_train_recipes",
            "raw_test_recipes",
            "clean_test_recipes",
            "raw_unique_ingredients",
            "canonical_unique_ingredients",
        ):
            if not _is_strict_int(ds.get(key)) or ds[key] < 0:
                errors.append(f"eval_report.dataset_stats.{key}: >= 0 int olmalıdır.")

    holdout = data.get("masked_ingredient_holdout")
    if not isinstance(holdout, dict):
        errors.append("eval_report.masked_ingredient_holdout: dict olmalıdır.")
    else:
        for metric_group in ("precision_at_k", "recall_at_k"):
            group_val = holdout.get(metric_group)
            if not isinstance(group_val, dict) or not group_val:
                errors.append(f"eval_report.masked_ingredient_holdout.{metric_group}: boş olmayan dict olmalıdır.")
            else:
                for k_str, score in group_val.items():
                    if not isinstance(k_str, str) or not _is_finite_number(score) or not (0.0 <= float(score) <= 1.0):
                        errors.append(
                            f"eval_report.masked_ingredient_holdout.{metric_group}[{k_str!r}]: [0, 1] aralığında olmalıdır."
                        )

    lp = data.get("link_prediction")
    if not isinstance(lp, dict):
        errors.append("eval_report.link_prediction: dict olmalıdır.")
    else:
        roc_auc = lp.get("roc_auc")
        if not _is_finite_number(roc_auc) or not (0.0 <= float(roc_auc) <= 1.0):
            errors.append("eval_report.link_prediction.roc_auc: [0, 1] aralığında olmalıdır.")
        if not isinstance(lp.get("method"), str) or not lp["method"].strip():
            errors.append("eval_report.link_prediction.method: boş olmayan str olmalıdır.")
        if not _is_strict_int(lp.get("num_test_edges")) or lp["num_test_edges"] < 0:
            errors.append("eval_report.link_prediction.num_test_edges: >= 0 int olmalıdır.")

    cp = data.get("cuisine_prediction")
    if not isinstance(cp, dict):
        errors.append("eval_report.cuisine_prediction: dict olmalıdır.")
    else:
        for key in ("accuracy", "macro_f1"):
            val = cp.get(key)
            if not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0):
                errors.append(f"eval_report.cuisine_prediction.{key}: [0, 1] aralığında olmalıdır.")
        if not isinstance(cp.get("split"), str) or not cp["split"].strip():
            errors.append("eval_report.cuisine_prediction.split: boş olmayan str olmalıdır.")
    return errors


# ==============================================================================
# 5. Toplu Artifact Kontrolü ve CLI Giriş Noktası
# ==============================================================================


def _load_json_safe(path: Path) -> tuple[object | None, str | None]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh), None
    except Exception as exc:
        return None, f"{path.name} JSON okuma hatası: {exc}"


def _load_pickle_safe(path: Path) -> tuple[object | None, str | None]:
    try:
        with path.open("rb") as fh:
            return pickle.load(fh), None
    except Exception as exc:
        return None, f"{path.name} pickle okuma hatası: {exc}"


def _validate_node2vec_kv(path: Path) -> list[str]:
    if not path.exists():
        return [f"node2vec.kv bulunamadı: {path}"]

    # 1. Gensim KeyedVectors formatı dene (kuruluysa)
    try:
        from gensim.models import KeyedVectors

        kv = KeyedVectors.load(str(path), mmap="r")
        if len(kv) == 0:
            return ["node2vec.kv içinde hiç vektör bulunamadı."]
        return []
    except ImportError:
        pass
    except Exception:
        # Gensim kurulu ama dosya pickle fallback formatında olabilir; aşağıda doğrula
        pass

    # 2. Pickle fallback formatı ({"nodes": list[str], "vectors": 2D array})
    obj, err = _load_pickle_safe(path)
    if err:
        return [f"node2vec.kv geçerli KeyedVectors veya pickle formatında yüklenemedi: {err}"]
    if not isinstance(obj, dict) or "nodes" not in obj or "vectors" not in obj:
        return ["node2vec.kv pickle sözlüğü 'nodes' ve 'vectors' anahtarlarını içermelidir."]
    nodes = obj["nodes"]
    vectors = obj["vectors"]
    if not isinstance(nodes, list) or len(nodes) == 0:
        return ["node2vec.kv içindeki 'nodes' boş olmayan bir liste olmalıdır."]
    if len(vectors) != len(nodes):
        return [
            f"node2vec.kv düğüm ({len(nodes)}) ve vektör ({len(vectors)}) sayıları eşleşmiyor."
        ]
    return []


def validate_all_present_artifacts(
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, dict[str, object]]:
    """`artifacts/` altındaki 11 kontrat dosyasını tarar ve doğrulama raporu döndürür."""
    report: dict[str, dict[str, object]] = {}

    json_validators = (
        ("clean_train.json", validate_clean_train),
        ("clean_test.json", validate_clean_test),
        ("louvain_clusters.json", validate_louvain_clusters),
        ("cuisine_centroids.json", validate_cuisine_centroids),
        ("eval_report.json", validate_eval_report),
    )
    pickle_validators = (
        ("bipartite.pkl", validate_bipartite_graph),
        ("projection_pmi.pkl", validate_projection_graph),
        ("recipe_sets.pkl", validate_recipe_sets),
    )

    ordered_specs: list[tuple[str, object]] = [
        ("clean_train.json", ("json", validate_clean_train)),
        ("clean_test.json", ("json", validate_clean_test)),
        ("bipartite.pkl", ("pickle", validate_bipartite_graph)),
        ("projection_pmi.pkl", ("pickle", validate_projection_graph)),
        ("recipe_sets.pkl", ("pickle", validate_recipe_sets)),
        ("node_metrics.csv", ("path", validate_node_metrics_csv)),
        ("louvain_clusters.json", ("json", validate_louvain_clusters)),
        ("core_subgraph.graphml", ("path", validate_core_subgraph_graphml)),
        ("node2vec.kv", ("path", _validate_node2vec_kv)),
        ("cuisine_centroids.json", ("json", validate_cuisine_centroids)),
        ("eval_report.json", ("json", validate_eval_report)),
    ]
    del json_validators, pickle_validators

    for filename, (loader_kind, validator) in ordered_specs:
        target = artifacts_dir / filename
        if not target.exists():
            report[filename] = {"status": "MISSING", "errors": []}
            continue
        if loader_kind == "json":
            obj, err = _load_json_safe(target)
            errors = [err] if err else validator(obj)
        elif loader_kind == "pickle":
            obj, err = _load_pickle_safe(target)
            errors = [err] if err else validator(obj)
        else:
            errors = validator(target)
        report[filename] = {
            "status": "VALID" if not errors else "INVALID",
            "errors": errors,
        }
    return report


def main() -> None:
    """Kontrat doğrulama CLI'ı (`python -m src.contracts`)."""
    parser = argparse.ArgumentParser(
        description=f"SNA Projesi Artifact Kontrat Doğrulayıcısı (v{CONTRACT_VERSION})"
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Kontrol edilecek artifacts dizini",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="MISSING artifact'lar için de çıkış kodu 1 döndürür",
    )
    args = parser.parse_args()

    results = validate_all_present_artifacts(args.artifacts_dir)
    print(f"SNA Kontrat Doğrulama (v{CONTRACT_VERSION}) — Dizin: {args.artifacts_dir}")
    print("-" * 72)

    has_invalid = False
    has_missing = False
    for name, info in results.items():
        status = str(info["status"])
        errors = list(info["errors"])
        if status == "INVALID":
            has_invalid = True
        elif status == "MISSING":
            has_missing = True
        print(f"  {name:26s} [{status}]")
        for err in errors[:5]:
            print(f"    - {err}")
        if len(errors) > 5:
            print(f"    ... (+{len(errors) - 5} ek hata)")

    if has_invalid or (args.strict and has_missing):
        sys.exit(1)


if __name__ == "__main__":
    main()
