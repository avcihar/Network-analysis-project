# Artifacts Kontrat Şeması (`artifacts/SCHEMA.md`)

**Sorumlu:** Harun Avcı (Faz 1 — Sistem Mimarisi & Kontratlar)

Bu proje **Kontrat Yaklaşımı** ile yürütülür: modüller birbirine doğrudan kırılgan kod bağımlılıkları yerine `artifacts/` klasöründeki standart dosya çıktıları üzerinden bağlanır. İlk fazda temiz veri hazırlanırken diğer ekip üyeleri `data/sample/` üzerindeki küçük örnek veriyle kendi modül iskeletlerini paralel olarak geliştirebilir.

---

## 1. Artifact Envanteri

| Dosya | Üretici (Sorumlu) | Tüketiciler | Format |
|---|---|---|---|
| `clean_train.json` | `src/preprocess.py` (Abdurrahman Güzel) | `src/build_graphs.py`, `src/train_and_eval.py`, `src/eval.py` | JSON |
| `clean_test.json` | `src/preprocess.py` (Abdurrahman Güzel) | `src/engine.py`, `app.py` | JSON |
| `bipartite.pkl` | `src/build_graphs.py` (Harun Avcı) | `src/engine.py` | Pickle (`nx.Graph`) |
| `projection_pmi.pkl` | `src/build_graphs.py` (Harun Avcı) | `src/sna_metrics.py`, `src/train_and_eval.py`, `src/engine.py`, `src/eval.py` | Pickle (`nx.Graph`) |
| `recipe_sets.pkl` | `src/build_graphs.py` (Harun Avcı) | `src/engine.py`, `src/eval.py` | Pickle (`dict`) |
| `node_metrics.csv` | `src/sna_metrics.py` (İbrahim Gündoğmuş) | `scripts/visualize.py`, `src/ui/analytics_tab.py` | CSV |
| `louvain_clusters.json` | `src/sna_metrics.py` (İbrahim Gündoğmuş) | `src/engine.py`, `src/ui/analytics_tab.py` | JSON |
| `core_subgraph.graphml` | `src/sna_metrics.py` (İbrahim Gündoğmuş) | Gephi (`visuals/gephi/`) | GraphML |
| `node2vec.kv` | `src/train_and_eval.py` (İbrahim Gündoğmuş) | `src/engine.py`, `src/eval.py` | Gensim `KeyedVectors` |
| `cuisine_centroids.json` | `src/train_and_eval.py` (İbrahim Gündoğmuş) | `src/engine.py`, `src/eval.py` | JSON |
| `eval_report.json` | `src/eval.py` (Abdurrahman Güzel) | `scripts/visualize.py`, `src/ui/analytics_tab.py` | JSON |

---

## 2. Dosya Yapıları ve Örnekler

### `clean_train.json`
Temizlenmiş ve kanonik forma indirilmiş eğitim tarifleri listesi (~6.700 ham malzemeden ~2.500–3.500 kanonik malzemeye indirilmiş).
```json
[
  {
    "id": 10259,
    "cuisine": "greek",
    "ingredients": ["romaine lettuce", "black olive", "grape tomato", "garlic", "feta cheese"]
  }
]
```

### `clean_test.json`
Etiketsiz (`cuisine` alanı olmayan) temizlenmiş test tarifleri listesi.
```json
[
  {
    "id": 18009,
    "ingredients": ["baking powder", "egg", "all-purpose flour", "raisin", "milk", "sugar"]
  }
]
```

### `bipartite.pkl` (`G_bi`)
- **Tip:** `networkx.Graph`
- **Düğümler:**
  - Tarif düğümleri: `bipartite=0`, `cuisine: str`
  - Malzeme düğümleri: `bipartite=1`, `idf_weight: float`, `is_staple: bool`
- **Kenarlar:** Tarif–malzeme üyelik kenarları.

### `projection_pmi.pkl` (`G_proj`)
- **Tip:** `networkx.Graph`
- **Düğümler:** Kanonik malzeme adları (`idf_weight: float`, `is_staple: bool`).
- **Kenarlar:** Malzeme–malzeme çiftleri arasında PMI ağırlığı (`weight: float`, `cooccurrence: int`).

### `recipe_sets.pkl`
Tarif kimliğinden (`int`) kanonik malzeme kümesi ve mutfak bilgisine hızlı erişim sözlüğü:
```python
{
    10259: {
        "cuisine": "greek",
        "ingredients": {"romaine lettuce", "black olive", "grape tomato", "garlic", "feta cheese"},
    }
}
```

### `node_metrics.csv`
Her malzeme düğümü için SNA merkezilik ve yapısal metrikleri:
```csv
ingredient,degree,weighted_degree,betweenness_centrality,clustering_coefficient,community_id,idf_weight,is_staple
garlic,1240,342.18,0.0412,0.285,2,0.92,True
```

### `louvain_clusters.json`
Louvain topluluk eşlemeleri ve küresel ağ metrikleri:
```json
{
  "node_to_community": {
    "garlic": 2,
    "olive oil": 2
  },
  "global_metrics": {
    "density": 0.014,
    "diameter": 6,
    "avg_shortest_path": 2.64,
    "modularity": 0.43
  }
}
```

### `core_subgraph.graphml`
Gephi üzerinde Louvain topluluk ve köprü malzeme haritaları üretmek için dışa aktarılan çekirdek alt graf.

### `node2vec.kv`
`gensim.models.KeyedVectors` formatında eğitilmiş malzeme embedding vektörleri.

### `cuisine_centroids.json`
20 mutfak sınıfı için Node2Vec vektörlerinin ortalama centroid temsilleri:
```json
{
  "italian": [0.012, -0.045, "..."],
  "mexican": [-0.031, 0.088, "..."]
}
```

### `eval_report.json`
Üç çevrimdışı değerlendirme protokolünün sonuç raporu:
```json
{
  "masked_ingredient_holdout": {
    "precision_at_k": {"5": 0.0, "10": 0.0},
    "recall_at_k": {"5": 0.0, "10": 0.0}
  },
  "link_prediction": {
    "roc_auc": 0.0
  },
  "cuisine_prediction": {
    "accuracy": 0.0,
    "macro_f1": 0.0,
    "split": "85/15 stratified"
  }
}
```
