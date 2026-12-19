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
    PROJECTION_PMI_PATH,
    RECIPE_SETS_PATH,
)
from src.contracts import (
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

        no_ctx = find_contextual_substitutes("butter", [], top_k=5)
        self.assertEqual(len(no_ctx["substitutes"]), 5)
        self.assertNotIn("all-purpose flour", [c["ingredient"] for c in no_ctx["substitutes"]])
        self.assertTrue(no_ctx["warnings"])

    def test_ibrahim_engine_stubs_remain_untouched(self) -> None:
        with self.assertRaises(NotImplementedError):
            predict_recipe_profile(["garlic", "tomato"])
        with self.assertRaises(NotImplementedError):
            build_recipe_blueprint(["garlic", "tomato"])


if __name__ == "__main__":
    unittest.main()
