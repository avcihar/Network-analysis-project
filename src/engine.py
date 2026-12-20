from __future__ import annotations

"""Deterministik Graf Sorgu ve Öneri Motoru (4 Çekirdek Fonksiyon).

Sahipler:
- Harun Avcı: recommend_recipes(), find_contextual_substitutes() (Faz 2 — Tamamlandı)
- İbrahim Gündoğmuş: predict_recipe_profile(), build_recipe_blueprint() (Faz 2 — Tamamlandı)
Girdi: artifacts/ altındaki graf, küme ve embedding çıktıları
Çıktı: src.contracts içinde tanımlı deterministik yanıt zarfı sözlükleri
"""

import json
import math
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from src.config import (
    BIPARTITE_GRAPH_PATH,
    CUISINE_CENTROIDS_PATH,
    LOUVAIN_CLUSTERS_PATH,
    NODE2VEC_KV_PATH,
    PROJECTION_PMI_PATH,
    RECIPE_SETS_PATH,
)
from src.contracts import (
    ATTR_IDF_WEIGHT,
    ATTR_IS_STAPLE,
    ATTR_WEIGHT,
    BI_NODE_TYPE_KEY,
    CUISINE_SET,
    NODE_TYPE_INGREDIENT,
    NODE_TYPE_RECIPE,
    ContextualSubstitutesResponse,
    RecipeBlueprintResponse,
    RecipeProfileResponse,
    RecipeSetEntry,
    RecommendRecipesResponse,
    RecommendedRecipe,
    SubstituteCandidate,
    parse_recipe_node_id,
)
from src.preprocess import clean_ingredient


# ==============================================================================
# 1. Bölüm: Öneri ve İkame Matematiği (Sahip: Harun Avcı)
# ==============================================================================

_PPR_ALPHA: float = 0.85
_PPR_MAX_ITER: int = 25
_PPR_TOL: float = 1e-6
_PPR_DEGREE_NORM_EXP: float = 0.5
_STAPLE_TELEPORT_SCALE: float = 0.35
_CONTRASTIVE_EPS: float = 0.03
_PENALTY_GAMMA_PPMI: float = 1.8
_PENALTY_GAMMA_EXCESS: float = 4.0


@dataclass
class _GraphEngineState:
    """Bipartite (G_bi), PPMI projeksiyon (G_proj) ve hızlı matris önbelleği."""

    node_to_idx: dict[str, int]
    recipe_indices: np.ndarray
    recipe_ids_by_pos: list[int]
    transition_matrix: sparse.csr_matrix
    idf_weights: dict[str, float]
    is_staple: dict[str, bool]
    recipe_sets: dict[int, RecipeSetEntry]
    ing_to_recipes: dict[str, set[int]]
    ppmi_adj: dict[str, dict[str, float]]
    ppmi_norms: dict[str, float]
    n_recipes: int


_ENGINE_CACHE: _GraphEngineState | None = None


def _build_engine_state(
    g_bi,
    g_proj,
    recipe_sets: dict[int, RecipeSetEntry],
) -> _GraphEngineState:
    """Yüklenen graflardan seyrek PPR geçiş matrisi ve ikame indekslerini kurar."""
    nodes = list(g_bi.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    n_nodes = len(nodes)

    recipe_indices_list: list[int] = []
    recipe_ids_by_pos: list[int] = []
    idf_weights: dict[str, float] = {}
    is_staple: dict[str, bool] = {}

    for idx, node in enumerate(nodes):
        attrs = g_bi.nodes[node]
        if attrs.get(BI_NODE_TYPE_KEY) == NODE_TYPE_RECIPE:
            recipe_indices_list.append(idx)
            recipe_ids_by_pos.append(parse_recipe_node_id(node))
        elif attrs.get(BI_NODE_TYPE_KEY) == NODE_TYPE_INGREDIENT:
            idf_weights[node] = float(attrs.get(ATTR_IDF_WEIGHT, 1.0))
            is_staple[node] = bool(attrs.get(ATTR_IS_STAPLE, False))

    # Sütun-stokastik geçiş matrisi P:
    # - Tarif -> Malzeme geçişi IDF ağırlıklı (ayırt edici malzemeleri öne çıkarır)
    # - Malzeme -> Tarif geçişi düzgün (1 / deg(i), yüksek dereceli staple'ları sönümler)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for node, col_idx in node_to_idx.items():
        neighbors = list(g_bi.neighbors(node))
        if not neighbors:
            continue
        node_type = g_bi.nodes[node].get(BI_NODE_TYPE_KEY)
        if node_type == NODE_TYPE_RECIPE:
            weights = [float(g_bi[node][nbr].get(ATTR_WEIGHT, idf_weights.get(nbr, 1.0))) for nbr in neighbors]
            total = sum(weights)
            if total <= 0.0:
                continue
            for nbr, w in zip(neighbors, weights):
                rows.append(node_to_idx[nbr])
                cols.append(col_idx)
                vals.append(w / total)
        else:
            prob = 1.0 / len(neighbors)
            for nbr in neighbors:
                rows.append(node_to_idx[nbr])
                cols.append(col_idx)
                vals.append(prob)

    transition_matrix = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (rows, cols)),
        shape=(n_nodes, n_nodes),
    )

    ing_to_recipes: dict[str, set[int]] = defaultdict(set)
    for rid, entry in recipe_sets.items():
        for ing in entry["ingredients"]:
            ing_to_recipes[ing].add(rid)

    ppmi_adj: dict[str, dict[str, float]] = {}
    ppmi_norms: dict[str, float] = {}
    for node in g_proj.nodes():
        nbr_map = {
            nbr: float(g_proj[node][nbr].get(ATTR_WEIGHT, 0.0))
            for nbr in g_proj.neighbors(node)
        }
        ppmi_adj[node] = nbr_map
        ppmi_norms[node] = math.sqrt(sum(w * w for w in nbr_map.values()))
        if node not in idf_weights:
            idf_weights[node] = float(g_proj.nodes[node].get(ATTR_IDF_WEIGHT, 1.0))
            is_staple[node] = bool(g_proj.nodes[node].get(ATTR_IS_STAPLE, False))

    return _GraphEngineState(
        node_to_idx=node_to_idx,
        recipe_indices=np.asarray(recipe_indices_list, dtype=np.int64),
        recipe_ids_by_pos=recipe_ids_by_pos,
        transition_matrix=transition_matrix,
        idf_weights=idf_weights,
        is_staple=is_staple,
        recipe_sets=recipe_sets,
        ing_to_recipes=dict(ing_to_recipes),
        ppmi_adj=ppmi_adj,
        ppmi_norms=ppmi_norms,
        n_recipes=len(recipe_sets),
    )


def _get_engine_state(
    bipartite_path: Path = BIPARTITE_GRAPH_PATH,
    projection_path: Path = PROJECTION_PMI_PATH,
    recipe_sets_path: Path = RECIPE_SETS_PATH,
) -> _GraphEngineState:
    """Graf artifact'larını diskten tek seferlik (lazy) yükler ve önbellekte tutar."""
    global _ENGINE_CACHE
    if _ENGINE_CACHE is None:
        with bipartite_path.open("rb") as fh:
            g_bi = pickle.load(fh)
        with projection_path.open("rb") as fh:
            g_proj = pickle.load(fh)
        with recipe_sets_path.open("rb") as fh:
            recipe_sets = pickle.load(fh)
        _ENGINE_CACHE = _build_engine_state(g_bi, g_proj, recipe_sets)
    return _ENGINE_CACHE


def _set_engine_state_for_tests(g_bi, g_proj, recipe_sets: dict[int, RecipeSetEntry]) -> None:
    """Birim testlerde sentetik küçük grafları enjekte etmek için yardımcı."""
    global _ENGINE_CACHE
    _ENGINE_CACHE = _build_engine_state(g_bi, g_proj, recipe_sets)


def _reset_engine_cache() -> None:
    """Önbelleği temizler."""
    global _ENGINE_CACHE, _PROFILE_CACHE
    _ENGINE_CACHE = None
    _PROFILE_CACHE = None


def _normalize_query_list(
    raw_ingredients: list[str],
    known_vocab: dict[str, int] | dict[str, dict[str, float]],
) -> tuple[list[str], list[str]]:
    """Ham malzeme listesini `clean_ingredient()` ile normalize edip bilinen/bilinmeyen ayırır."""
    known: list[str] = []
    unknown: list[str] = []
    seen_known: set[str] = set()
    seen_unknown: set[str] = set()

    for raw in raw_ingredients:
        if not isinstance(raw, str) or not raw.strip():
            continue
        cleaned = clean_ingredient(raw)
        if not cleaned:
            continue
        if cleaned in known_vocab:
            if cleaned not in seen_known:
                seen_known.add(cleaned)
                known.append(cleaned)
        else:
            if cleaned not in seen_unknown:
                seen_unknown.add(cleaned)
                unknown.append(cleaned)
    return known, unknown


def _structural_ppmi_cosine(
    state: _GraphEngineState,
    target: str,
    candidate: str,
) -> float:
    """G_proj üzerinde doğrudan (target, candidate) kenarını hariç tutan PPMI kosinüs benzerliği."""
    t_nbrs = state.ppmi_adj.get(target, {})
    c_nbrs = state.ppmi_adj.get(candidate, {})
    t_norm = state.ppmi_norms.get(target, 0.0)
    c_norm = state.ppmi_norms.get(candidate, 0.0)
    if t_norm <= 0.0 or c_norm <= 0.0:
        return 0.0
    small, big = (t_nbrs, c_nbrs) if len(t_nbrs) < len(c_nbrs) else (c_nbrs, t_nbrs)
    dot = sum(w * big[k] for k, w in small.items() if k in big and k != target and k != candidate)
    return dot / (t_norm * c_norm)


def recommend_recipes(
    ingredients: list[str],
    top_k: int = 10,
) -> RecommendRecipesResponse:
    """Ana malzemeleri öne çıkaran IDF-ağırlıklı Personalized PageRank (PPR)
    tabanlı tarif önerisi döndürür.
    """
    warnings: list[str] = []
    if top_k <= 0:
        return {
            "query_ingredients": [],
            "unknown_ingredients": [],
            "recommendations": [],
            "warnings": ["top_k pozitif bir tam sayı olmalıdır."],
        }

    state = _get_engine_state()
    known, unknown = _normalize_query_list(ingredients or [], state.node_to_idx)
    # Tarif düğüm adlarının yanlışlıkla malzeme gibi sorgulanmasını engelle
    known = [ing for ing in known if ing in state.idf_weights]

    if unknown:
        warnings.append(f"Grafta bulunmayan malzemeler yok sayıldı: {', '.join(unknown)}")
    if not known:
        warnings.append("Geçerli en az bir malzeme girilmediği için tarif önerilemedi.")
        return {
            "query_ingredients": [],
            "unknown_ingredients": unknown,
            "recommendations": [],
            "warnings": warnings,
        }

    # IDF-ağırlıklı ve staple-sönümlemeli kişiselleştirme (teleportation) vektörü
    n_nodes = state.transition_matrix.shape[0]
    teleport = np.zeros(n_nodes, dtype=np.float64)
    raw_weights = [
        state.idf_weights[ing] * (_STAPLE_TELEPORT_SCALE if state.is_staple.get(ing, False) else 1.0)
        for ing in known
    ]
    w_sum = sum(raw_weights)
    for ing, w in zip(known, raw_weights):
        teleport[state.node_to_idx[ing]] = w / w_sum

    scores = teleport.copy()
    for _ in range(_PPR_MAX_ITER):
        next_scores = _PPR_ALPHA * (state.transition_matrix @ scores) + (1.0 - _PPR_ALPHA) * teleport
        if float(np.abs(next_scores - scores).sum()) < _PPR_TOL:
            scores = next_scores
            break
        scores = next_scores

    recipe_scores = scores[state.recipe_indices]
    # Derece-normalize IDF-PPR: 40-50 malzemeli dev tariflerin yalnızca yüksek
    # düğüm derecesi yüzünden küçük ve odaklı tarifleri bastırmasını önler.
    recipe_degrees = np.fromiter(
        (max(1, len(state.recipe_sets[rid]["ingredients"])) for rid in state.recipe_ids_by_pos),
        dtype=np.float64,
        count=len(state.recipe_ids_by_pos),
    )
    norm_scores = recipe_scores / np.power(recipe_degrees, _PPR_DEGREE_NORM_EXP)
    positive_positions = np.flatnonzero(norm_scores > 0.0)
    ranked_positions = sorted(
        positive_positions.tolist(),
        key=lambda pos: (-float(norm_scores[pos]), state.recipe_ids_by_pos[pos]),
    )[:top_k]

    query_set = set(known)
    recommendations: list[RecommendedRecipe] = []
    for pos in ranked_positions:
        rid = state.recipe_ids_by_pos[pos]
        entry = state.recipe_sets[rid]
        recipe_ings = entry["ingredients"]
        matched = sorted(query_set & recipe_ings)
        missing = sorted(recipe_ings - query_set)
        coverage = len(matched) / len(recipe_ings) if recipe_ings else 0.0
        recommendations.append(
            {
                "recipe_id": rid,
                "cuisine": entry["cuisine"],
                "score": round(float(norm_scores[pos]), 6),
                "matched_ingredients": matched,
                "missing_ingredients": missing,
                "coverage_ratio": round(coverage, 4),
            }
        )

    return {
        "query_ingredients": known,
        "unknown_ingredients": unknown,
        "recommendations": recommendations,
        "warnings": warnings,
    }


def find_contextual_substitutes(
    target_ingredient: str,
    context_ingredients: list[str],
    top_k: int = 5,
) -> ContextualSubstitutesResponse:
    """Birlikte kullanım cezalı + bağlam PMI'lı bağlam duyarlı malzeme ikamesi bulur
    (ör. butter - all-purpose flour karışıklığını önleyecek şekilde).
    """
    warnings: list[str] = []
    cleaned_target = clean_ingredient(target_ingredient) if isinstance(target_ingredient, str) else ""
    if top_k <= 0:
        return {
            "target_ingredient": cleaned_target,
            "context_ingredients": [],
            "unknown_ingredients": [],
            "substitutes": [],
            "warnings": ["top_k pozitif bir tam sayı olmalıdır."],
        }

    state = _get_engine_state()
    known_ctx, unknown = _normalize_query_list(context_ingredients or [], state.ppmi_adj)
    known_ctx = [c for c in known_ctx if c != cleaned_target]

    if not cleaned_target or cleaned_target not in state.ppmi_adj:
        if cleaned_target and cleaned_target not in unknown:
            unknown.insert(0, cleaned_target)
        warnings.append(
            f"Hedef malzeme ({target_ingredient!r}) projeksiyon grafında bulunamadı."
        )
        return {
            "target_ingredient": cleaned_target,
            "context_ingredients": known_ctx,
            "unknown_ingredients": unknown,
            "substitutes": [],
            "warnings": warnings,
        }

    if unknown:
        warnings.append(f"Grafta bulunmayan bağlam malzemeleri yok sayıldı: {', '.join(unknown)}")
    if not known_ctx:
        warnings.append("Bağlam malzemesi verilmedi; genel yapısal benzerlik ve ikame cezası kullanıldı.")

    target_recipes = state.ing_to_recipes.get(cleaned_target, set())
    df_target = len(target_recipes)
    exclude = {cleaned_target} | set(known_ctx)
    ctx_w_sum = sum(state.idf_weights.get(c, 1.0) for c in known_ctx) or 1.0

    # 1. Bağlam eşleşmeli kontrastif ikame analizi (R_without vs R_with, sönümlenmiş mutfak eşleme)
    c_in: dict[str, float] = defaultdict(float)
    c_out: dict[str, float] = defaultdict(float)
    w_in_total = 0.0
    w_out_total = 0.0

    if known_ctx:
        r_match_cnt: Counter[int] = Counter()
        r_match_idf: dict[int, float] = defaultdict(float)
        for ctx_item in known_ctx:
            w_ctx = state.idf_weights.get(ctx_item, 1.0)
            for rid in state.ing_to_recipes.get(ctx_item, ()):
                r_match_cnt[rid] += 1
                r_match_idf[rid] += w_ctx

        min_support = min(15, max(2, state.n_recipes // 200))
        min_k = min(2, len(known_ctx))
        while min_k > 1:
            n_in = sum(1 for rid, cnt in r_match_cnt.items() if cnt >= min_k and rid in target_recipes)
            n_out = sum(1 for rid, cnt in r_match_cnt.items() if cnt >= min_k and rid not in target_recipes)
            if n_in >= min_support and n_out >= min_support:
                break
            min_k -= 1

        cui_in: dict[str, float] = defaultdict(float)
        cui_out: dict[str, float] = defaultdict(float)
        selected: list[tuple[int, str, set[str], float, bool]] = []
        for rid, cnt in r_match_cnt.items():
            if cnt < min_k:
                continue
            entry = state.recipe_sets[rid]
            weight = (cnt ** 2) * (r_match_idf[rid] ** 2)
            is_in = rid in target_recipes
            selected.append((rid, entry["cuisine"], entry["ingredients"], weight, is_in))
            (cui_in if is_in else cui_out)[entry["cuisine"]] += weight

        tot_in = sum(cui_in.values()) or 1.0
        tot_out = sum(cui_out.values()) or 1.0
        for _, cuisine, ings, weight, is_in in selected:
            if is_in:
                w_in_total += weight
                for ing in ings:
                    if ing not in exclude:
                        c_in[ing] += weight
            else:
                p_cui_in = cui_in.get(cuisine, 0.0) / tot_in
                if p_cui_in <= 0.0:
                    continue
                p_cui_out = cui_out[cuisine] / tot_out
                matched_w = weight * math.sqrt(p_cui_in / p_cui_out)
                w_out_total += matched_w
                for ing in ings:
                    if ing not in exclude:
                        c_out[ing] += matched_w

    use_contrastive = bool(known_ctx and w_in_total > 0.0 and w_out_total > 0.0 and c_out)
    min_cand_df = min(20, max(1, int(state.n_recipes * 0.0005)))
    candidate_pool = [
        cand
        for cand in (c_out if use_contrastive else state.ppmi_adj)
        if cand not in exclude
        and cand in state.ppmi_adj
        and len(state.ing_to_recipes.get(cand, ())) >= min_cand_df
    ]

    scored: list[SubstituteCandidate] = []
    for cand in candidate_pool:
        cand_recipes = state.ing_to_recipes.get(cand, set())
        df_cand = len(cand_recipes)
        if df_cand == 0 or df_target == 0:
            continue

        struct_sim = _structural_ppmi_cosine(state, cleaned_target, cand)

        # Birlikte kullanım cezası: tamamlayıcı çiftler (ör. butter + all-purpose flour)
        # yüksek pozitif PMI ve beklenti üstü koşullu olasılıkla ağır biçimde cezalandırılır.
        direct_co = len(target_recipes & cand_recipes)
        direct_ppmi = state.ppmi_adj[cleaned_target].get(cand, 0.0)
        excess_co = max(
            0.0,
            (direct_co / df_target) - (df_cand / state.n_recipes),
            (direct_co / df_cand) - (df_target / state.n_recipes),
        )
        penalty_factor = math.exp(
            -(_PENALTY_GAMMA_PPMI * direct_ppmi + _PENALTY_GAMMA_EXCESS * excess_co)
        )
        cooccurrence_penalty = 1.0 - penalty_factor

        global_pmi = (
            math.log2((direct_co * state.n_recipes) / (df_target * df_cand))
            if direct_co > 0
            else -3.0
        )
        exclusivity_bonus = 1.0 + 0.35 * min(2.5, max(0.0, -global_pmi))

        context_pmi = (
            sum(
                state.idf_weights.get(x, 1.0) * state.ppmi_adj[cand].get(x, 0.0)
                for x in known_ctx
            )
            / ctx_w_sum
            if known_ctx
            else 0.0
        )

        if use_contrastive:
            p_out = c_out[cand] / w_out_total
            p_in = c_in.get(cand, 0.0) / w_in_total
            if p_out <= p_in:
                continue
            replace_signal = (p_out - p_in) * math.log2(
                (p_out + _CONTRASTIVE_EPS) / (p_in + _CONTRASTIVE_EPS)
            )
            score = (
                replace_signal
                * exclusivity_bonus
                * (1.0 + math.tanh(context_pmi))
                * (1.0 + 2.5 * struct_sim)
                * penalty_factor
            )
        else:
            freq_conf = df_cand / (df_cand + min(30.0, max(1.0, state.n_recipes * 0.001)))
            score = (
                struct_sim
                * exclusivity_bonus
                * (1.0 + math.tanh(context_pmi))
                * penalty_factor
                * freq_conf
            )

        if score <= 0.0:
            continue

        scored.append(
            {
                "ingredient": cand,
                "score": round(float(score), 6),
                "context_pmi": round(float(context_pmi), 4),
                "cooccurrence_penalty": round(float(cooccurrence_penalty), 4),
                "structural_similarity": round(float(struct_sim), 4),
                "is_staple": bool(state.is_staple.get(cand, False)),
            }
        )

    scored.sort(key=lambda item: (-item["score"], item["ingredient"]))
    return {
        "target_ingredient": cleaned_target,
        "context_ingredients": known_ctx,
        "unknown_ingredients": unknown,
        "substitutes": scored[:top_k],
        "warnings": warnings,
    }


# ==============================================================================
# 2. Bölüm: Mutfak Profili Tahmini ve Tarif İskeleti (Sahip: İbrahim Gündoğmuş)
# ==============================================================================


@dataclass
class _ProfileArtifactsState:
    """Louvain kümeleri, topluluk-mutfak olasılıkları, centroid ve Node2Vec önbelleği."""

    node_to_comm: dict[str, int]
    comm_cuisine_probs: dict[int, dict[str, float]]
    centroids: dict[str, np.ndarray]
    wv: dict[str, np.ndarray]


_PROFILE_CACHE: _ProfileArtifactsState | None = None


def _load_node2vec_vectors() -> dict[str, np.ndarray]:
    """Node2Vec vektörlerini resmi `node2vec.kv` kontratından (Gensim veya pickle) yükler."""
    try:
        from gensim.models import KeyedVectors

        kv = KeyedVectors.load(str(NODE2VEC_KV_PATH), mmap="r")
        return {key: np.asarray(kv[key], dtype=np.float32) for key in kv.index_to_key}
    except Exception:
        with NODE2VEC_KV_PATH.open("rb") as fh:
            payload = pickle.load(fh)
        return {
            str(n): np.asarray(vec, dtype=np.float32)
            for n, vec in zip(payload["nodes"], payload["vectors"])
        }


def _compute_comm_cuisine_probs(
    state: _GraphEngineState,
    node_to_comm: dict[str, int],
) -> dict[int, dict[str, float]]:
    """Her Louvain topluluğu k için IDF-ağırlıklı P(cuisine | community = k) dağılımı."""
    comm_cui_mass: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for entry in state.recipe_sets.values():
        cuisine = entry["cuisine"]
        for ing in entry["ingredients"]:
            cid = node_to_comm.get(ing)
            if cid is not None:
                comm_cui_mass[cid][cuisine] += state.idf_weights.get(ing, 1.0)

    probs: dict[int, dict[str, float]] = {}
    for cid, cui_map in comm_cui_mass.items():
        total = sum(cui_map.values()) or 1.0
        probs[cid] = {cui: mass / total for cui, mass in cui_map.items()}
    return probs


def _get_profile_artifacts(state: _GraphEngineState) -> _ProfileArtifactsState:
    """Louvain kümeleri, topluluk-mutfak dağılımı, centroid ve Node2Vec vektörlerini önbellekli yükler."""
    global _PROFILE_CACHE
    if _PROFILE_CACHE is None:
        with LOUVAIN_CLUSTERS_PATH.open("r", encoding="utf-8") as fh:
            louvain = json.load(fh)
        node_to_comm: dict[str, int] = {
            str(k): int(v) for k, v in louvain["node_to_community"].items()
        }

        with CUISINE_CENTROIDS_PATH.open("r", encoding="utf-8") as fh:
            centroids = {
                c: np.asarray(vec, dtype=np.float32) for c, vec in json.load(fh).items()
            }

        wv = _load_node2vec_vectors()
        comm_cuisine_probs = _compute_comm_cuisine_probs(state, node_to_comm)
        _PROFILE_CACHE = _ProfileArtifactsState(
            node_to_comm=node_to_comm,
            comm_cuisine_probs=comm_cuisine_probs,
            centroids=centroids,
            wv=wv,
        )
    return _PROFILE_CACHE


def predict_recipe_profile(ingredients: list[str]) -> RecipeProfileResponse:
    """test.json tarifleri ve canlı girdiler için 3 sinyalli
    (PPR + Louvain + Node2Vec) mutfak yakınlık profilini tahmin eder.
    """
    state = _get_engine_state()
    prof = _get_profile_artifacts(state)
    known, unknown = _normalize_query_list(ingredients or [], state.node_to_idx)
    known = [ing for ing in known if ing in state.idf_weights]

    warnings: list[str] = []
    if unknown:
        warnings.append(f"Grafta bulunmayan malzemeler yok sayıldı: {', '.join(unknown)}")
    if not known:
        warnings.append("Geçerli en az bir malzeme girilmediği için profil tahmin edilemedi.")
        return {
            "query_ingredients": [],
            "unknown_ingredients": unknown,
            "predicted_cuisine": None,
            "top_cuisines": [],
            "dominant_communities": [],
            "warnings": warnings,
        }

    # Sinyal 1: Node2Vec Centroid Kosinüs Benzerliği
    emb_ings = [i for i in known if i in prof.wv]
    if emb_ings:
        q_vec = np.mean([prof.wv[i] for i in emb_ings], axis=0)
        q_vec = q_vec / (float(np.linalg.norm(q_vec)) + 1e-9)
        n2v_scores = {c: max(0.0, float(np.dot(q_vec, cv))) for c, cv in prof.centroids.items()}
    else:
        n2v_scores = {c: 0.0 for c in prof.centroids}

    # Sinyal 2: Harun'un recommend_recipes (IDF-PPR) çıktısından mutfak dağılımı
    ppr_resp = recommend_recipes(known, top_k=30)
    ppr_by_cuisine: dict[str, float] = defaultdict(float)
    for rec in ppr_resp["recommendations"]:
        ppr_by_cuisine[rec["cuisine"]] += rec["score"]
    max_ppr = max(ppr_by_cuisine.values(), default=1.0) or 1.0
    ppr_scores = {c: ppr_by_cuisine.get(c, 0.0) / max_ppr for c in prof.centroids}

    # Sinyal 3: Gerçek Louvain Topluluk-Mutfak Uyum Skoru (IDF-ağırlıklı P(cuisine | comm))
    comm_counts = Counter(prof.node_to_comm[i] for i in known if i in prof.node_to_comm)
    dominant_communities = [cid for cid, _ in comm_counts.most_common(3)]
    comm_idf_mass: dict[int, float] = defaultdict(float)
    for ing in known:
        cid = prof.node_to_comm.get(ing)
        if cid is not None:
            comm_idf_mass[cid] += state.idf_weights.get(ing, 1.0)
    total_comm_mass = sum(comm_idf_mass.values())

    louv_raw: dict[str, float] = {}
    for c in prof.centroids:
        if total_comm_mass > 0.0:
            louv_raw[c] = sum(
                (mass / total_comm_mass) * prof.comm_cuisine_probs.get(cid, {}).get(c, 0.0)
                for cid, mass in comm_idf_mass.items()
            )
        else:
            louv_raw[c] = 0.0
    max_louv = max(louv_raw.values(), default=1.0) or 1.0
    louv_scores = {c: louv_raw[c] / max_louv for c in prof.centroids}

    scored_cuisines = []
    for c in prof.centroids:
        s_n2v = n2v_scores[c]
        s_ppr = ppr_scores[c]
        s_louv = louv_scores[c]
        combined = 0.45 * s_ppr + 0.40 * s_n2v + 0.15 * s_louv
        scored_cuisines.append(
            {
                "cuisine": c,
                "combined_score": round(float(combined), 4),
                "ppr_score": round(float(s_ppr), 4),
                "louvain_score": round(float(s_louv), 4),
                "node2vec_score": round(float(s_n2v), 4),
            }
        )

    scored_cuisines.sort(key=lambda x: (-x["combined_score"], x["cuisine"]))
    predicted = scored_cuisines[0]["cuisine"] if scored_cuisines else None

    return {
        "query_ingredients": known,
        "unknown_ingredients": unknown,
        "predicted_cuisine": predicted,
        "top_cuisines": scored_cuisines[:5],
        "dominant_communities": dominant_communities,
        "warnings": warnings,
    }


def build_recipe_blueprint(
    ingredients: list[str],
    target_cuisine: str | None = None,
) -> RecipeBlueprintResponse:
    """Verilen çekirdek malzemeler ve isteğe bağlı hedef mutfak için
    sıfırdan tarif iskeleti (eksik tamamlayıcılar + graf skorları) oluşturur.
    """
    state = _get_engine_state()
    prof = _get_profile_artifacts(state)
    known, unknown = _normalize_query_list(ingredients or [], state.node_to_idx)
    known = [ing for ing in known if ing in state.idf_weights]

    warnings: list[str] = []
    if unknown:
        warnings.append(f"Grafta bulunmayan malzemeler yok sayıldı: {', '.join(unknown)}")

    resolved_cuisine: str | None = None
    if target_cuisine is not None:
        normalized_cuisine = str(target_cuisine).strip().lower()
        if normalized_cuisine in CUISINE_SET:
            resolved_cuisine = normalized_cuisine
        else:
            warnings.append(
                f"Geçersiz hedef mutfak ({target_cuisine!r}) yok sayıldı; 20 kanonik mutfaktan biri olmalıdır."
            )

    if not known and resolved_cuisine is None:
        warnings.append("En az bir geçerli malzeme veya hedef mutfak belirtilmelidir.")
        return {
            "seed_ingredients": [],
            "unknown_ingredients": unknown,
            "target_cuisine": None,
            "suggested_additions": [],
            "reference_recipes": [],
            "warnings": warnings,
        }

    if resolved_cuisine is None and known:
        profile = predict_recipe_profile(known)
        resolved_cuisine = profile["predicted_cuisine"]

    c_vec = prof.centroids.get(resolved_cuisine) if resolved_cuisine else None
    ppr_resp = recommend_recipes(known, top_k=5) if known else {"recommendations": []}
    reference_recipes = ppr_resp["recommendations"]

    exclude = set(known)
    cand_scores: list[tuple[str, float, bool]] = []
    for node, vec in prof.wv.items():
        if node in exclude or node not in state.ppmi_adj:
            continue
        cuisine_sim = max(0.0, float(np.dot(vec, c_vec))) if c_vec is not None else 0.0
        pmi_sum = sum(state.ppmi_adj.get(s, {}).get(node, 0.0) for s in known)
        total = 0.55 * cuisine_sim + 0.45 * min(pmi_sum / 5.0, 1.0)
        if total > 0.0:
            cand_scores.append((node, round(float(total), 4), bool(state.is_staple.get(node, False))))

    cand_scores.sort(key=lambda x: (-x[1], x[0]))
    suggested_additions = [
        {
            "ingredient": ing,
            "score": sc,
            "role": "temel_baglayici" if is_st else "tamamlayici_karakter",
            "is_staple": is_st,
        }
        for ing, sc, is_st in cand_scores[:8]
    ]

    return {
        "seed_ingredients": known,
        "unknown_ingredients": unknown,
        "target_cuisine": resolved_cuisine,
        "suggested_additions": suggested_additions,
        "reference_recipes": reference_recipes,
        "warnings": warnings,
    }