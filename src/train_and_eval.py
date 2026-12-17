from __future__ import annotations

"""Graf Öğrenme (Node2Vec), 20 Mutfak Centroid'i ve Adamic-Adar Skorlama.

Sahip: İbrahim Gündoğmuş
Çapraz İnceleme: Harun Avcı
Girdi: artifacts/projection_pmi.pkl, artifacts/clean_train.json
Çıktı: artifacts/node2vec.kv, artifacts/cuisine_centroids.json
"""

from pathlib import Path


def train_node2vec(g_proj, output_path: Path):
    """Malzeme projeksiyon grafı üzerinde Node2Vec embedding modelini eğitir ve kaydeder."""
    raise NotImplementedError("İbrahim Gündoğmuş tarafından Faz 2'de implemente edilecek.")


def compute_cuisine_centroids(recipes: list[dict], embeddings) -> dict[str, list[float]]:
    """20 mutfak sınıfı için ortalama Node2Vec centroid vektörlerini hesaplar."""
    raise NotImplementedError("İbrahim Gündoğmuş tarafından Faz 2'de implemente edilecek.")


def compute_adamic_adar_scores(g_proj, ebunch=None):
    """Malzeme çiftleri için Adamic-Adar bağlantı tahmin skorlarını hesaplar."""
    raise NotImplementedError("İbrahim Gündoğmuş tarafından Faz 2'de implemente edilecek.")


def main() -> None:
    """Node2Vec eğitimini ve mutfak centroid hesaplamasını çalıştırır."""
    raise NotImplementedError("İbrahim Gündoğmuş tarafından Faz 2'de implemente edilecek.")


if __name__ == "__main__":
    main()
