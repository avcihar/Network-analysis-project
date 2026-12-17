from __future__ import annotations

"""Çevrimdışı Model Değerlendirme Paketi.

Sahip: Abdurrahman Güzel (~90-110 satır hedef)
Çapraz İnceleme: Beyzanur Tiril
Girdi: artifacts/clean_train.json, artifacts/projection_pmi.pkl, artifacts/recipe_sets.pkl
Çıktı: artifacts/eval_report.json
"""


def evaluate_masked_ingredient_holdout(
    recipes: list[dict],
    k_values: tuple[int, ...] = (5, 10),
) -> dict:
    """Maskelenmiş malzeme holdout testi ile Precision@K ve Recall@K hesaplar."""
    raise NotImplementedError("Abdurrahman Güzel tarafından Faz 3'te implemente edilecek.")


def evaluate_link_prediction(g_proj) -> dict:
    """Bağlantı tahmini (Link Prediction) protokolü ile ROC-AUC skorunu hesaplar."""
    raise NotImplementedError("Abdurrahman Güzel tarafından Faz 3'te implemente edilecek.")


def evaluate_cuisine_prediction(
    recipes: list[dict],
    test_size: float = 0.15,
    random_state: int = 42,
) -> dict:
    """%85/%15 tabakalı ayrımla mutfak yakınlık testi (Accuracy, Macro-F1) çalıştırır."""
    raise NotImplementedError("Abdurrahman Güzel tarafından Faz 3'te implemente edilecek.")


def main() -> None:
    """Üç çevrimdışı değerlendirme protokolünü çalıştırıp eval_report.json yazar."""
    raise NotImplementedError("Abdurrahman Güzel tarafından Faz 3'te implemente edilecek.")


if __name__ == "__main__":
    main()
