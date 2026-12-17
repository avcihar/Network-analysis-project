from __future__ import annotations

"""Merkezi dosya, kontrat sürümü ve matematiksel eşik sabitleri.

Sahip: Harun Avcı (Faz 1 — Sistem Mimarisi & Kontratlar)
"""

from pathlib import Path

CONTRACT_VERSION: str = "1.0.0"

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_SAMPLE_DIR: Path = PROJECT_ROOT / "data" / "sample"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
VISUALS_GEPHI_DIR: Path = PROJECT_ROOT / "visuals" / "gephi"
VISUALS_FIGURES_DIR: Path = PROJECT_ROOT / "visuals" / "figures"

# Ham ve paralel geliştirme örnek veri setleri
RAW_TRAIN_PATH: Path = DATA_RAW_DIR / "train.json"
RAW_TEST_PATH: Path = DATA_RAW_DIR / "test.json"
SAMPLE_TRAIN_PATH: Path = DATA_SAMPLE_DIR / "sample_train.json"
SAMPLE_TEST_PATH: Path = DATA_SAMPLE_DIR / "sample_test.json"

# Faz 1: Temizlenmiş veri kontratları (Abdurrahman Güzel)
CLEAN_TRAIN_PATH: Path = ARTIFACTS_DIR / "clean_train.json"
CLEAN_TEST_PATH: Path = ARTIFACTS_DIR / "clean_test.json"

# Faz 2: Graf kontratları (Harun Avcı)
BIPARTITE_GRAPH_PATH: Path = ARTIFACTS_DIR / "bipartite.pkl"
PROJECTION_PMI_PATH: Path = ARTIFACTS_DIR / "projection_pmi.pkl"
RECIPE_SETS_PATH: Path = ARTIFACTS_DIR / "recipe_sets.pkl"

# Faz 2: SNA metrikleri & graf öğrenme kontratları (İbrahim Gündoğmuş)
NODE_METRICS_PATH: Path = ARTIFACTS_DIR / "node_metrics.csv"
LOUVAIN_CLUSTERS_PATH: Path = ARTIFACTS_DIR / "louvain_clusters.json"
CORE_SUBGRAPH_PATH: Path = ARTIFACTS_DIR / "core_subgraph.graphml"
NODE2VEC_KV_PATH: Path = ARTIFACTS_DIR / "node2vec.kv"
CUISINE_CENTROIDS_PATH: Path = ARTIFACTS_DIR / "cuisine_centroids.json"

# Faz 3: Değerlendirme raporu kontratı (Abdurrahman Güzel)
EVAL_REPORT_PATH: Path = ARTIFACTS_DIR / "eval_report.json"

# Mimari ve graf oluşturma sabitleri
RECIPE_NODE_PREFIX: str = "recipe::"
STAPLE_DOC_FREQ_RATIO: float = 0.15
MIN_COOCCURRENCE_COUNT: int = 3
MIN_PMI_WEIGHT: float = 0.0
CORE_SUBGRAPH_TOP_N: int = 300
DEFAULT_RANDOM_STATE: int = 42
