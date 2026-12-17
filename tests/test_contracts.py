from __future__ import annotations

"""Faz 1 Kontrat Şemaları, Doğrulayıcılar ve Örnek Veri Birim Testleri.

Sahip: Harun Avcı
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from src.config import ARTIFACTS_DIR, SAMPLE_TEST_PATH, SAMPLE_TRAIN_PATH
from src.contracts import (
    ATTR_COOCCURRENCE,
    ATTR_CUISINE,
    ATTR_DOC_FREQ,
    ATTR_IDF_WEIGHT,
    ATTR_IS_STAPLE,
    ATTR_WEIGHT,
    BI_BIPARTITE_KEY,
    BI_NODE_TYPE_KEY,
    CORE_SUBGRAPH_NODE_ATTRS,
    CUISINES,
    NODE_METRICS_COLUMNS,
    NODE_TYPE_INGREDIENT,
    NODE_TYPE_RECIPE,
    make_recipe_node_id,
    parse_recipe_node_id,
    validate_all_present_artifacts,
    validate_bipartite_graph,
    validate_clean_test,
    validate_clean_train,
    validate_core_subgraph_graphml,
    validate_cuisine_centroids,
    validate_eval_report,
    validate_louvain_clusters,
    validate_node_metrics_csv,
    validate_projection_graph,
    validate_recipe_sets,
)


class TestContractsAndSamples(unittest.TestCase):
    def test_sample_train_valid_and_stratified(self) -> None:
        with SAMPLE_TRAIN_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(validate_clean_train(data), [])
        self.assertEqual(len(data), 200)
        self.assertEqual({row["cuisine"] for row in data}, set(CUISINES))

    def test_sample_test_valid(self) -> None:
        with SAMPLE_TEST_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(validate_clean_test(data, expected_count=40), [])

    def test_recipe_node_id_roundtrip_and_errors(self) -> None:
        node_id = make_recipe_node_id(10259)
        self.assertEqual(node_id, "recipe::10259")
        self.assertEqual(parse_recipe_node_id(node_id), 10259)
        with self.assertRaises(TypeError):
            make_recipe_node_id(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_recipe_node_id("garlic")

    def test_validate_clean_train_rejects_invalid_cases(self) -> None:
        bad = [
            {"id": True, "cuisine": "unknown_cuisine", "ingredients": ["salt", "salt", ""]},
            {"id": 1, "cuisine": "greek", "ingredients": ["garlic"]},
            {"id": 1, "cuisine": "greek", "ingredients": ["olive oil"]},
        ]
        errors = validate_clean_train(bad)
        self.assertTrue(any("bool olmayan int" in e for e in errors))
        self.assertTrue(any("geçerli 20 mutfaktan" in e for e in errors))
        self.assertTrue(any("tekrarlanan malzeme" in e for e in errors))
        self.assertTrue(any("boş olmayan str" in e for e in errors))
        self.assertTrue(any("tekrarlanan tarif kimliği" in e for e in errors))

    def test_validate_clean_test_rejects_cuisine_and_wrong_count(self) -> None:
        bad = [{"id": 18009, "cuisine": "greek", "ingredients": ["garlic"]}]
        errors = validate_clean_test(bad, expected_count=2)
        self.assertTrue(any("beklenen kayıt sayısı" in e for e in errors))
        self.assertTrue(any("'cuisine' alanı bulunmamalıdır" in e for e in errors))

    def test_validate_bipartite_graph_valid_and_invalid(self) -> None:
        g = nx.Graph()
        r_node = make_recipe_node_id(10)
        g.add_node(r_node, **{BI_NODE_TYPE_KEY: NODE_TYPE_RECIPE, BI_BIPARTITE_KEY: 0, ATTR_CUISINE: "italian"})
        g.add_node(
            "garlic",
            **{
                BI_NODE_TYPE_KEY: NODE_TYPE_INGREDIENT,
                BI_BIPARTITE_KEY: 1,
                ATTR_IDF_WEIGHT: 2.5,
                ATTR_IS_STAPLE: True,
                ATTR_DOC_FREQ: 50,
            },
        )
        g.add_edge(r_node, "garlic")
        self.assertEqual(validate_bipartite_graph(g), [])

        g.add_node(
            "tomato",
            **{
                BI_NODE_TYPE_KEY: NODE_TYPE_INGREDIENT,
                BI_BIPARTITE_KEY: 1,
                ATTR_IDF_WEIGHT: -1.0,
                ATTR_IS_STAPLE: "yes",
                ATTR_DOC_FREQ: 0,
            },
        )
        g.add_edge("garlic", "tomato")
        errors = validate_bipartite_graph(g)
        self.assertTrue(any("idf_weight > 0" in e for e in errors))
        self.assertTrue(any("is_staple bool" in e for e in errors))
        self.assertTrue(any("doc_freq >= 1" in e for e in errors))
        self.assertTrue(any("bir tarif ile bir malzeme arasında" in e for e in errors))

    def test_validate_projection_graph_valid_and_invalid(self) -> None:
        g = nx.Graph()
        g.add_node("garlic", **{ATTR_IDF_WEIGHT: 2.1, ATTR_IS_STAPLE: True, ATTR_DOC_FREQ: 100})
        g.add_node("olive oil", **{ATTR_IDF_WEIGHT: 2.2, ATTR_IS_STAPLE: True, ATTR_DOC_FREQ: 95})
        g.add_edge("garlic", "olive oil", **{ATTR_WEIGHT: 1.45, ATTR_COOCCURRENCE: 40})
        self.assertEqual(validate_projection_graph(g), [])

        g.add_edge("garlic", "olive oil", **{ATTR_WEIGHT: 0.0, ATTR_COOCCURRENCE: 0})
        errors = validate_projection_graph(g)
        self.assertTrue(any("PPMI weight > 0" in e for e in errors))
        self.assertTrue(any("cooccurrence >= 1" in e for e in errors))

    def test_validate_recipe_sets(self) -> None:
        valid = {10259: {"cuisine": "greek", "ingredients": {"garlic", "olive oil"}}}
        self.assertEqual(validate_recipe_sets(valid), [])
        invalid = {True: {"cuisine": "mars", "ingredients": set()}}
        self.assertGreaterEqual(len(validate_recipe_sets(invalid)), 1)

    def test_validate_node_metrics_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "node_metrics.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(NODE_METRICS_COLUMNS))
                writer.writeheader()
                writer.writerow(
                    {
                        "ingredient": "garlic",
                        "degree": 120,
                        "weighted_degree": 45.2,
                        "betweenness_centrality": 0.05,
                        "clustering_coefficient": 0.35,
                        "community_id": 1,
                        "idf_weight": 2.4,
                        "is_staple": "True",
                    }
                )
            self.assertEqual(validate_node_metrics_csv(csv_path), [])

            bad_path = Path(tmpdir) / "bad.csv"
            bad_path.write_text("ingredient,degree\ngarlic,10\n", encoding="utf-8")
            self.assertTrue(validate_node_metrics_csv(bad_path))

    def test_validate_louvain_clusters(self) -> None:
        valid = {
            "node_to_community": {"garlic": 0, "olive oil": 0},
            "community_top_ingredients": {"0": ["garlic", "olive oil"]},
            "global_metrics": {
                "num_nodes": 2,
                "num_edges": 1,
                "density": 1.0,
                "diameter": 1,
                "avg_shortest_path": 1.0,
                "modularity": 0.0,
                "num_communities": 1,
            },
        }
        self.assertEqual(validate_louvain_clusters(valid), [])

        invalid = {"node_to_community": {}, "community_top_ingredients": {}, "global_metrics": {"density": 2.0}}
        self.assertGreaterEqual(len(validate_louvain_clusters(invalid)), 2)

    def test_validate_core_subgraph_graphml(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            graphml_path = Path(tmpdir) / "core_subgraph.graphml"
            g = nx.Graph()
            attrs = {
                "label": "garlic",
                "community_id": 0,
                "degree": 10,
                "weighted_degree": 12.5,
                "betweenness_centrality": 0.1,
                "clustering_coefficient": 0.4,
                "idf_weight": 2.0,
                "is_staple": True,
            }
            g.add_node("garlic", **attrs)
            g.add_node("tomato", **{**attrs, "label": "tomato"})
            g.add_edge("garlic", "tomato", weight=1.8)
            nx.write_graphml(g, graphml_path)
            self.assertEqual(validate_core_subgraph_graphml(graphml_path), [])

            g_bad = nx.Graph()
            g_bad.add_node("garlic", label="garlic")
            bad_path = Path(tmpdir) / "bad.graphml"
            nx.write_graphml(g_bad, bad_path)
            errors = validate_core_subgraph_graphml(bad_path)
            self.assertTrue(any(attr in errors[0] for attr in CORE_SUBGRAPH_NODE_ATTRS))

    def test_validate_cuisine_centroids(self) -> None:
        valid = {c: [0.1 * (i + 1), -0.2] for i, c in enumerate(CUISINES)}
        self.assertEqual(validate_cuisine_centroids(valid), [])

        bad = dict(valid)
        bad.pop("greek")
        bad["italian"] = [0.1]
        errors = validate_cuisine_centroids(bad)
        self.assertTrue(any("eksik mutfaklar" in e for e in errors))
        self.assertTrue(any("uyuşmuyor" in e for e in errors))

    def test_validate_eval_report(self) -> None:
        valid = {
            "dataset_stats": {
                "raw_train_recipes": 39774,
                "clean_train_recipes": 39774,
                "raw_test_recipes": 9944,
                "clean_test_recipes": 9944,
                "raw_unique_ingredients": 6714,
                "canonical_unique_ingredients": 2950,
            },
            "masked_ingredient_holdout": {
                "precision_at_k": {"5": 0.42, "10": 0.35},
                "recall_at_k": {"5": 0.31, "10": 0.48},
            },
            "link_prediction": {
                "roc_auc": 0.89,
                "method": "adamic_adar",
                "num_test_edges": 500,
            },
            "cuisine_prediction": {
                "accuracy": 0.78,
                "macro_f1": 0.74,
                "split": "85/15 stratified",
            },
        }
        self.assertEqual(validate_eval_report(valid), [])

        bad = {**valid, "link_prediction": {"roc_auc": 1.5, "method": "", "num_test_edges": -1}}
        self.assertGreaterEqual(len(validate_eval_report(bad)), 3)

    def test_validate_all_present_artifacts_reports_missing_cleanly(self) -> None:
        results = validate_all_present_artifacts(ARTIFACTS_DIR)
        self.assertEqual(len(results), 11)
        for info in results.values():
            self.assertIn(info["status"], {"MISSING", "VALID"})
            self.assertEqual(info["errors"], [])


if __name__ == "__main__":
    unittest.main()
