from __future__ import annotations

"""Harun Avcı — Faz 2 Graf Oluşturucu ve PPR/İkame Motoru Testleri.

Sahip: Harun Avcı
"""

import unittest

from src.build_graphs import (
    build_bipartite_graph,
    build_pmi_projection,
    build_recipe_sets,
    compute_idf_and_staples,
)
from src.config import (
    BIPARTITE_GRAPH_PATH,
    CUISINE_CENTROIDS_PATH,
    LOUVAIN_CLUSTERS_PATH,
    NODE2VEC_KV_PATH,
    PROJECTION_PMI_PATH,
    RECIPE_SETS_PATH,
)
from src.contracts import (
    CUISINE_SET,
    validate_bipartite_graph,
    validate_projection_graph,
    validate_recipe_sets,
)
from src.engine import (
    _reset_engine_cache,
    _set_engine_state_for_tests,
    build_recipe_blueprint,
    find_contextual_substitutes,
    predict_recipe_profile,
    recommend_recipes,
)


class TestBuildGraphsUnit(unittest.TestCase):
    def setUp(self) -> None:
        self.recipes = [
            {"id": 1, "cuisine": "italian", "ingredients": ["salt", "olive oil", "tomato", "basil"]},
            {"id": 2, "cuisine": "italian", "ingredients": ["salt", "olive oil", "tomato", "garlic"]},
            {"id": 3, "cuisine": "italian", "ingredients": ["salt", "olive oil", "tomato", "oregano"]},
            {"id": 4, "cuisine": "french", "ingredients": ["salt", "butter", "all-purpose flour", "sugar"]},
            {"id": 5, "cuisine": "french", "ingredients": ["salt", "butter", "all-purpose flour", "egg"]},
            {"id": 6, "cuisine": "french", "ingredients": ["salt", "butter", "all-purpose flour", "milk"]},
            {"id": 7, "cuisine": "greek", "ingredients": ["salt", "olive oil", "feta cheese", "cucumber"]},
            {"id": 8, "cuisine": "greek", "ingredients": ["salt", "olive oil", "feta cheese", "oregano"]},
            {"id": 9, "cuisine": "indian", "ingredients": ["salt", "chicken", "curry powder", "coconut milk"]},
            {"id": 10, "cuisine": "indian", "ingredients": ["salt", "chicken", "curry powder", "tomato"]},
        ]

    def test_idf_staples_and_graphs_pass_contracts(self) -> None:
        idf, staples = compute_idf_and_staples(self.recipes)
        self.assertIn("salt", staples)
        self.assertGreater(idf["curry powder"], idf["salt"])

        g_bi = build_bipartite_graph(self.recipes, idf, staples)
        g_proj = build_pmi_projection(self.recipes, idf, staples, min_cooccurrence=2)
        recipe_sets = build_recipe_sets(self.recipes)

        self.assertEqual(validate_bipartite_graph(g_bi), [])
        self.assertEqual(validate_projection_graph(g_proj), [])
        self.assertEqual(validate_recipe_sets(recipe_sets), [])
        self.assertTrue(g_proj.has_edge("butter", "all-purpose flour"))
        self.assertGreater(g_proj["butter"]["all-purpose flour"]["weight"], 0.0)

    def test_synthetic_engine_ppr_prefers_distinctive_ingredients(self) -> None:
        idf, staples = compute_idf_and_staples(self.recipes)
        g_bi = build_bipartite_graph(self.recipes, idf, staples)
        g_proj = build_pmi_projection(self.recipes, idf, staples, min_cooccurrence=2)
        recipe_sets = build_recipe_sets(self.recipes)

        try:
            _set_engine_state_for_tests(g_bi, g_proj, recipe_sets)
            res = recommend_recipes(["salt", "curry powder", "chicken"], top_k=2)
            self.assertEqual(res["unknown_ingredients"], [])
            self.assertEqual(len(res["recommendations"]), 2)
            top_cuisines = [r["cuisine"] for r in res["recommendations"]]
            self.assertEqual(top_cuisines, ["indian", "indian"])
        finally:
            _reset_engine_cache()


@unittest.skipUnless(
    BIPARTITE_GRAPH_PATH.exists() and PROJECTION_PMI_PATH.exists() and RECIPE_SETS_PATH.exists(),
    "Gerçek graf artifact'ları üretilmediği için entegrasyon testi atlandı.",
)
class TestHarunFaz2Integration(unittest.TestCase):
    def tearDown(self) -> None:
        _reset_engine_cache()

    def test_recommend_recipes_standard_and_edge_cases(self) -> None:
        res = recommend_recipes(["2 tbsp extra-virgin olive oil", "Roma tomatoes", "garlic cloves"], top_k=5)
        self.assertEqual(res["unknown_ingredients"], [])
        self.assertEqual(len(res["recommendations"]), 5)
        self.assertEqual(res["recommendations"][0]["cuisine"], "italian")
        self.assertGreater(res["recommendations"][0]["score"], 0.0)

        bad = recommend_recipes(["", "   ", "bilinmeyen_urun_123"], top_k=5)
        self.assertEqual(bad["recommendations"], [])
        self.assertTrue(bad["warnings"])
        self.assertTrue(bad["unknown_ingredients"])

    def test_butter_substitute_avoids_flour_in_savory_context(self) -> None:
        res = find_contextual_substitutes(
            "unsalted butter",
            ["boneless skinless chicken breasts", "tomato paste", "Roma tomatoes"],
            top_k=5,
        )
        self.assertEqual(res["target_ingredient"], "butter")
        names = [c["ingredient"] for c in res["substitutes"]]
        self.assertTrue(names)
        self.assertNotIn("all-purpose flour", names)
        self.assertEqual(names[0], "olive oil")

    def test_butter_substitute_in_baking_context(self) -> None:
        res = find_contextual_substitutes(
            "butter",
            ["all-purpose flour", "sugar", "eggs"],
            top_k=5,
        )
        names = [c["ingredient"] for c in res["substitutes"]]
        self.assertTrue(names)
        self.assertNotIn("all-purpose flour", names)
        self.assertEqual(names[0], "vegetable oil")

    def test_substitute_invalid_target_and_empty_context(self) -> None:
        bad = find_contextual_substitutes("bilinmeyen_urun_999", ["garlic"], top_k=5)
        self.assertEqual(bad["substitutes"], [])
        self.assertTrue(bad["warnings"])

        # BUG-006 regresyon: Bağlamsız butter ikamesi black pepper/flour yerine gerçek yağlar önermeli
        no_ctx = find_contextual_substitutes("butter", [], top_k=5)
        names = [c["ingredient"] for c in no_ctx["substitutes"]]
        self.assertEqual(len(names), 5)
        self.assertIn(names[0], {"vegetable oil", "olive oil"})
        self.assertIn("olive oil", names[:3])
        self.assertNotIn("black pepper", names)
        self.assertNotIn("all-purpose flour", names)
        self.assertTrue(no_ctx["warnings"])

        # Karşı-olgusal ikiz (counterfactual twin) kalitesi: çeşitli bağlamsız malzemeler
        checks = {
            "olive oil": {"vegetable oil", "canola oil", "butter", "oil"},
            "milk": {"buttermilk", "half and half", "cream"},
            "sugar": {"brown sugar", "honey"},
            "all-purpose flour": {"bread flour", "self rising flour", "cake flour"},
            "chicken": {"ground beef", "pork", "shrimp", "beef", "turkey"},
            "garlic": {"garlic powder", "garlic paste"},
            "parmesan cheese": {"pecorino cheese", "romano cheese", "cheddar cheese"},
            "soy sauce": {"tamari soy sauce", "fish sauce"},
        }
        for target, expected_top1 in checks.items():
            sub_res = find_contextual_substitutes(target, [], top_k=5)
            sub_names = [c["ingredient"] for c in sub_res["substitutes"]]
            self.assertTrue(sub_names, f"{target} için bağlamsız ikame boş döndü")
            self.assertIn(
                sub_names[0],
                expected_top1,
                f"{target} bağlamsız #1 ikame beklenmeyen çıktı: {sub_names}",
            )

    @unittest.skipUnless(
        LOUVAIN_CLUSTERS_PATH.exists()
        and CUISINE_CENTROIDS_PATH.exists()
        and NODE2VEC_KV_PATH.exists(),
        "Faz 2 profil artifact'ları (louvain/node2vec/centroids) üretilmediği için atlandı.",
    )
    def test_predict_recipe_profile_three_signals_and_louvain_discrimination(self) -> None:
        mex = predict_recipe_profile(["tortilla", "cilantro", "lime juice", "jalapeno", "avocado"])
        self.assertEqual(mex["predicted_cuisine"], "mexican")
        self.assertTrue(mex["dominant_communities"])
        scores_by_cui = {item["cuisine"]: item for item in mex["top_cuisines"]}
        self.assertGreater(scores_by_cui["mexican"]["louvain_score"], 0.5)
        # H4 regresyon: Louvain skoru sabit değil, mutfaklar arasında ayrım yapmalı
        distinct_louv = {item["louvain_score"] for item in mex["top_cuisines"]}
        self.assertGreater(len(distinct_louv), 1)

        ita = predict_recipe_profile(["garlic", "tomato", "olive oil", "basil", "parmesan cheese"])
        self.assertEqual(ita["predicted_cuisine"], "italian")

        bad = predict_recipe_profile(["", "bilinmeyen_urun_999"])
        self.assertIsNone(bad["predicted_cuisine"])
        self.assertEqual(bad["top_cuisines"], [])
        self.assertTrue(bad["warnings"])

    @unittest.skipUnless(
        LOUVAIN_CLUSTERS_PATH.exists()
        and CUISINE_CENTROIDS_PATH.exists()
        and NODE2VEC_KV_PATH.exists(),
        "Faz 2 profil artifact'ları (louvain/node2vec/centroids) üretilmediği için atlandı.",
    )
    def test_build_recipe_blueprint_edge_cases(self) -> None:
        # H1 regresyon: G_bi'de olup G_proj'da olmayan nadir malzeme KeyError fırlatmamalı
        bp_rare = build_recipe_blueprint(["white almond bark", "garlic"])
        self.assertIn(bp_rare["target_cuisine"], CUISINE_SET)
        self.assertTrue(bp_rare["suggested_additions"])

        # H5 regresyon: Geçersiz target_cuisine uyarılıp otomatik tahmine dönmeli
        bp_bad_cui = build_recipe_blueprint(["garlic", "olive oil"], target_cuisine="mars_mutfagi")
        self.assertTrue(any("Geçersiz hedef mutfak" in w for w in bp_bad_cui["warnings"]))
        self.assertIn(bp_bad_cui["target_cuisine"], CUISINE_SET)
        self.assertTrue(bp_bad_cui["suggested_additions"])

        bp_empty = build_recipe_blueprint([], target_cuisine=None)
        self.assertIsNone(bp_empty["target_cuisine"])
        self.assertEqual(bp_empty["suggested_additions"], [])
        self.assertTrue(bp_empty["warnings"])


if __name__ == "__main__":
    unittest.main()
