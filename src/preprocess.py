from __future__ import annotations

"""Veri / NLP Ön İşleme Hattı.

Sahip: Abdurrahman Güzel (~100-120 satır hedef)
Çapraz İnceleme: Beyzanur Tiril
Kontrat Şeması: artifacts/SCHEMA.md (v1.0.0) & src/contracts.py
Girdi: data/raw/train.json, data/raw/test.json
Çıktı: artifacts/clean_train.json, artifacts/clean_test.json
"""

from pathlib import Path

from src.contracts import TestRecipe, TrainRecipe


def clean_ingredient(raw_ingredient: str) -> str:
    """Tek bir malzeme adını küçük harf, birim/sıfat/marka temizliği, lemmatizasyon
    ve eşanlamlı birleştirme uygulayarak kanonik forma indirir.
    """
    raise NotImplementedError("Abdurrahman Güzel tarafından Faz 1'de implemente edilecek.")


def preprocess_dataset(
    input_path: Path,
    output_path: Path,
) -> list[TrainRecipe] | list[TestRecipe]:
    """Ham JSON veri setini temizler ve belirtilen kontrat yoluna yazar."""
    raise NotImplementedError("Abdurrahman Güzel tarafından Faz 1'de implemente edilecek.")


def main() -> None:
    """train.json ve test.json için NLP temizleme hattını çalıştırır."""
    raise NotImplementedError("Abdurrahman Güzel tarafından Faz 1'de implemente edilecek.")


if __name__ == "__main__":
    main()
