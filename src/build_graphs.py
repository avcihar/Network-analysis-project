from __future__ import annotations

"""Tarif-Malzeme Bipartite ve PPMI-Ağırlıklı Projeksiyon Graf Oluşturucu.

Sahip: Harun Avcı (Faz 2 — Graf ve Öneri/İkame Matematiği)
Çapraz İnceleme: Abdurrahman Güzel
Kontrat Sabitleri:
- Bipartite tarif düğüm ön eki: src.config.RECIPE_NODE_PREFIX ("recipe::")
- Staple eşiği: src.config.STAPLE_DOC_FREQ_RATIO (0.15)
- PPMI kenar filtresi: cooccurrence >= MIN_COOCCURRENCE_COUNT (3) ve PMI > MIN_PMI_WEIGHT (0.0)
Girdi: artifacts/clean_train.json
Çıktı: artifacts/bipartite.pkl, artifacts/projection_pmi.pkl, artifacts/recipe_sets.pkl
"""

import json
import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

from src.config import (
    BIPARTITE_GRAPH_PATH,
    CLEAN_TRAIN_PATH,
    MIN_COOCCURRENCE_COUNT,
    MIN_PMI_WEIGHT,
    PROJECTION_PMI_PATH,
    RECIPE_SETS_PATH,
    STAPLE_DOC_FREQ_RATIO,
)
from src.contracts import (
    ATTR_COOCCURRENCE,
    ATTR_CUISINE,
    ATTR_DOC_FREQ,
    ATTR_IDF_WEIGHT,
    ATTR_IS_STAPLE,
    ATTR_PMI,
    ATTR_WEIGHT,
    BI_BIPARTITE_KEY,
    BI_NODE_TYPE_KEY,
    NODE_TYPE_INGREDIENT,
    NODE_TYPE_RECIPE,
    RecipeSetEntry,
    TrainRecipe,
    make_recipe_node_id,
    validate_bipartite_graph,
    validate_projection_graph,
    validate_recipe_sets,
)


def _compute_doc_freq(recipes: list[TrainRecipe]) -> Counter[str]:
    """Her kanonik malzemenin kaç farklı tarifte geçtiğini (df) sayar."""
    doc_freq: Counter[str] = Counter()
    for recipe in recipes:
        for ingredient in set(recipe["ingredients"]):
            doc_freq[ingredient] += 1
    return doc_freq


def compute_idf_and_staples(
    recipes: list[TrainRecipe],
) -> tuple[dict[str, float], set[str]]:
    """Her malzeme için IDF ağırlığını hesaplar ve temel (staple) malzemeleri belirler.

    Formül (SCHEMA.md §4.3):
        idf(i) = ln((N + 1) / (df(i) + 1)) + 1.0
        is_staple(i) = (df(i) / N) >= STAPLE_DOC_FREQ_RATIO
    """
    n_recipes = len(recipes)
    if n_recipes == 0:
        return {}, set()

    doc_freq = _compute_doc_freq(recipes)
    idf_weights: dict[str, float] = {
        ing: math.log((n_recipes + 1.0) / (count + 1.0)) + 1.0
        for ing, count in doc_freq.items()
    }
    staples: set[str] = {
        ing
        for ing, count in doc_freq.items()
        if (count / n_recipes) >= STAPLE_DOC_FREQ_RATIO
    }
    return idf_weights, staples


def build_bipartite_graph(
    recipes: list[TrainRecipe],
    idf_weights: dict[str, float],
    staples: set[str],
) -> nx.Graph:
    """Tarif-Malzeme Bipartite grafını (G_bi) ve düğüm/kenar niteliklerini oluşturur."""
    doc_freq = _compute_doc_freq(recipes)
    g_bi = nx.Graph()

    for ingredient, count in doc_freq.items():
        g_bi.add_node(
            ingredient,
            **{
                BI_NODE_TYPE_KEY: NODE_TYPE_INGREDIENT,
                BI_BIPARTITE_KEY: 1,
                ATTR_IDF_WEIGHT: float(idf_weights[ingredient]),
                ATTR_IS_STAPLE: bool(ingredient in staples),
                ATTR_DOC_FREQ: int(count),
            },
        )

    for recipe in recipes:
        recipe_node = make_recipe_node_id(int(recipe["id"]))
        g_bi.add_node(
            recipe_node,
            **{
                BI_NODE_TYPE_KEY: NODE_TYPE_RECIPE,
                BI_BIPARTITE_KEY: 0,
                ATTR_CUISINE: str(recipe["cuisine"]),
            },
        )
        for ingredient in set(recipe["ingredients"]):
            g_bi.add_edge(
                recipe_node,
                ingredient,
                **{ATTR_WEIGHT: float(idf_weights[ingredient])},
            )

    return g_bi


def build_pmi_projection(
    recipes: list[TrainRecipe],
    idf_weights: dict[str, float],
    staples: set[str],
    min_cooccurrence: int = MIN_COOCCURRENCE_COUNT,
    min_pmi: float = MIN_PMI_WEIGHT,
) -> nx.Graph:
    """Malzeme-Malzeme PPMI-ağırlıklı projeksiyon grafını (G_proj) oluşturur.

    Yalnızca cooccurrence >= min_cooccurrence ve PMI(u, v) > min_pmi koşulunu
    sağlayan kesin pozitif (PPMI) kenarlar ve bu kenarlara katılan düğümler eklenir.
    """
    n_recipes = len(recipes)
    doc_freq = _compute_doc_freq(recipes)
    coocc: dict[str, Counter[str]] = defaultdict(Counter)

    for recipe in recipes:
        ings = sorted(set(recipe["ingredients"]))
        for idx, u in enumerate(ings):
            row = coocc[u]
            for v in ings[idx + 1 :]:
                row[v] += 1

    g_proj = nx.Graph()
    for u, neighbors in coocc.items():
        df_u = doc_freq[u]
        for v, count in neighbors.items():
            if count < min_cooccurrence:
                continue
            pmi = math.log2((count * n_recipes) / (df_u * doc_freq[v]))
            if pmi <= min_pmi:
                continue
            for node in (u, v):
                if node not in g_proj:
                    g_proj.add_node(
                        node,
                        **{
                            ATTR_IDF_WEIGHT: float(idf_weights[node]),
                            ATTR_IS_STAPLE: bool(node in staples),
                            ATTR_DOC_FREQ: int(doc_freq[node]),
                        },
                    )
            g_proj.add_edge(
                u,
                v,
                **{
                    ATTR_WEIGHT: float(pmi),
                    ATTR_PMI: float(pmi),
                    ATTR_COOCCURRENCE: int(count),
                },
            )

    return g_proj


def build_recipe_sets(recipes: list[TrainRecipe]) -> dict[int, RecipeSetEntry]:
    """Tarif kimliği -> kanonik malzeme kümesi ve mutfak eşleme sözlüğünü üretir."""
    return {
        int(recipe["id"]): {
            "cuisine": str(recipe["cuisine"]),
            "ingredients": set(recipe["ingredients"]),
        }
        for recipe in recipes
    }


def _save_pickle(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> None:
    """Temizlenmiş eğitim verisinden graf artifact'larını üretir, doğrular ve diske yazar."""
    t0 = time.perf_counter()
    with CLEAN_TRAIN_PATH.open("r", encoding="utf-8") as fh:
        recipes: list[TrainRecipe] = json.load(fh)

    idf_weights, staples = compute_idf_and_staples(recipes)
    g_bi = build_bipartite_graph(recipes, idf_weights, staples)
    g_proj = build_pmi_projection(recipes, idf_weights, staples)
    recipe_sets = build_recipe_sets(recipes)

    for label, errors in (
        ("bipartite.pkl", validate_bipartite_graph(g_bi)),
        ("projection_pmi.pkl", validate_projection_graph(g_proj)),
        ("recipe_sets.pkl", validate_recipe_sets(recipe_sets)),
    ):
        if errors:
            raise ValueError(f"{label} kontrat doğrulamasından geçemedi: {errors[:5]}")

    _save_pickle(g_bi, BIPARTITE_GRAPH_PATH)
    _save_pickle(g_proj, PROJECTION_PMI_PATH)
    _save_pickle(recipe_sets, RECIPE_SETS_PATH)

    elapsed = time.perf_counter() - t0
    print(f"Graf üretimi tamamlandı ({elapsed:.2f} sn)")
    print(
        f"  G_bi   : {g_bi.number_of_nodes()} düğüm, {g_bi.number_of_edges()} kenar -> {BIPARTITE_GRAPH_PATH}"
    )
    print(
        f"  G_proj : {g_proj.number_of_nodes()} düğüm, {g_proj.number_of_edges()} kenar -> {PROJECTION_PMI_PATH}"
    )
    print(f"  Sets   : {len(recipe_sets)} tarif -> {RECIPE_SETS_PATH}")
    print(f"  Staples ({len(staples)}): {sorted(staples)}")


if __name__ == "__main__":
    main()
