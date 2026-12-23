from __future__ import annotations

"""Ağ ve Model Değerlendirme Grafikleri Üretim Scripti.

Sahip: Beyzanur Tiril
Çapraz İnceleme: Muhammad Hamza İqbal
Girdi: artifacts/node_metrics.csv, artifacts/eval_report.json
Çıktı: visuals/figures/*.png

Çalıştırma: python -m scripts.visualize
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Ekran açmadan doğrudan PNG dosyası üretir
import matplotlib.pyplot as plt
import pandas as pd

from src.config import EVAL_REPORT_PATH, NODE_METRICS_PATH, VISUALS_FIGURES_DIR

BAR_COLOR = "#257de0"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"
TOP_N = 12


def _style_axis(ax, grid_axis: str) -> None:
    """Tüm grafiklerde ortak, sade eksen görünümünü uygular."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED_COLOR, length=0)


def _save(fig, output_path: Path) -> None:
    """Hedef klasörü oluşturur, grafiği kaydeder ve belleği boşaltır."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_degree_distribution(node_metrics_path: Path, output_path: Path) -> None:
    """Malzeme ağı derece dağılımı grafiğini üretir ve kaydeder."""
    degrees = pd.read_csv(node_metrics_path)["degree"]
    counts = degrees[degrees > 0].value_counts().sort_index()
    median = degrees.median()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(counts.index, counts.values, s=30, color=BAR_COLOR, alpha=0.65, linewidths=0)
    # Birkaç malzemenin derecesi çok yüksek olduğu için iki eksen de logaritmiktir.
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(median, color=MUTED_COLOR, linestyle="--", linewidth=1.2)
    ax.text(median * 1.1, counts.max(), f"median = {median:.0f}", color=MUTED_COLOR, va="top")
    ax.set_title("Degree distribution of the ingredient network (log-log)", loc="left", color=TEXT_COLOR)
    ax.set_xlabel("Degree (number of connected ingredients)", color=MUTED_COLOR)
    ax.set_ylabel("Number of ingredients", color=MUTED_COLOR)
    _style_axis(ax, "both")
    _save(fig, output_path)


def plot_centrality_summary(node_metrics_path: Path, output_path: Path) -> None:
    """En yüksek merkezilik (Degree, Betweenness) değerine sahip düğümleri görselleştirir."""
    df = pd.read_csv(node_metrics_path)
    panels = (
        ("degree", "Degree: most connected", "{:.0f}"),
        ("betweenness_centrality", "Betweenness: bridge ingredients", "{:.4f}"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (column, title, number_format) in zip(axes, panels):
        # barh aşağıdan yukarı çizer; ters çevirince en büyük değer en üstte olur.
        top = df.nlargest(TOP_N, column).iloc[::-1]
        bars = ax.barh(top["ingredient"], top[column], color=BAR_COLOR, height=0.65)
        ax.bar_label(bars, fmt=number_format, padding=4, color=TEXT_COLOR, fontsize=9)
        ax.set_title(title, loc="left", color=TEXT_COLOR)
        ax.margins(x=0.14)
        _style_axis(ax, "x")
    fig.tight_layout(w_pad=3)
    _save(fig, output_path)


def plot_evaluation_metrics(eval_report_path: Path, output_path: Path) -> None:
    """P@K, R@K, ROC-AUC, Accuracy ve Macro-F1 değerlendirme grafiklerini üretir."""
    report = json.loads(eval_report_path.read_text(encoding="utf-8"))
    holdout = report["masked_ingredient_holdout"]

    scores: dict[str, float] = {}
    for k, value in holdout["precision_at_k"].items():
        scores[f"Holdout: Precision@{k}"] = value
    for k, value in holdout["recall_at_k"].items():
        scores[f"Holdout: Recall@{k}"] = value
    scores["Link prediction: ROC-AUC"] = report["link_prediction"]["roc_auc"]
    scores["Cuisine: Accuracy"] = report["cuisine_prediction"]["accuracy"]
    scores["Cuisine: Macro-F1"] = report["cuisine_prediction"]["macro_f1"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(list(scores), list(scores.values()), color=BAR_COLOR, height=0.6)
    ax.bar_label(bars, fmt="{:.3f}", padding=4, color=TEXT_COLOR)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_title("Offline evaluation results", loc="left", color=TEXT_COLOR)
    # eval.py uygulamadaki motoru değil, ayrı temel yöntemleri ölçer (bkz. src/eval.py).
    fig.text(
        0.01, -0.06,
        "Baselines from src/eval.py: holdout = co-occurrence similarity, cuisine = Naive Bayes.\n"
        "They do not measure the app's PPR or 3-signal models.",
        color=MUTED_COLOR, fontsize=9,
    )
    _style_axis(ax, "x")
    _save(fig, output_path)


def main() -> None:
    """Tüm Python grafiklerini visuals/figures/ dizinine üretir."""
    jobs = (
        (plot_degree_distribution, NODE_METRICS_PATH, "degree_distribution.png"),
        (plot_centrality_summary, NODE_METRICS_PATH, "centrality_summary.png"),
        (plot_evaluation_metrics, EVAL_REPORT_PATH, "evaluation_metrics.png"),
    )
    for plot_function, input_path, file_name in jobs:
        output_path = VISUALS_FIGURES_DIR / file_name
        plot_function(input_path, output_path)
        print(f"Grafik kaydedildi -> {output_path}")


if __name__ == "__main__":
    main()