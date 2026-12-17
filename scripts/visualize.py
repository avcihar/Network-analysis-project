from __future__ import annotations

"""Ağ ve Model Değerlendirme Grafikleri Üretim Scripti.

Sahip: Beyzanur Tiril
Çapraz İnceleme: Muhammad Hamza İqbal
Girdi: artifacts/node_metrics.csv, artifacts/eval_report.json
Çıktı: visuals/figures/*.png
"""

from pathlib import Path


def plot_degree_distribution(node_metrics_path: Path, output_path: Path) -> None:
    """Malzeme ağı derece dağılımı grafiğini üretir ve kaydeder."""
    raise NotImplementedError("Beyzanur Tiril tarafından Faz 3'te implemente edilecek.")


def plot_centrality_summary(node_metrics_path: Path, output_path: Path) -> None:
    """En yüksek merkezilik (Degree, Betweenness) değerine sahip düğümleri görselleştirir."""
    raise NotImplementedError("Beyzanur Tiril tarafından Faz 3'te implemente edilecek.")


def plot_evaluation_metrics(eval_report_path: Path, output_path: Path) -> None:
    """P@K, R@K, ROC-AUC, Accuracy ve Macro-F1 değerlendirme grafiklerini üretir."""
    raise NotImplementedError("Beyzanur Tiril tarafından Faz 3'te implemente edilecek.")


def main() -> None:
    """Tüm Python grafiklerini visuals/figures/ dizinine üretir."""
    raise NotImplementedError("Beyzanur Tiril tarafından Faz 3'te implemente edilecek.")


if __name__ == "__main__":
    main()
