# Artifacts ve Modül Kontrat Şartnamesi (`artifacts/SCHEMA.md`)

**Sürüm:** `v1.0.0` (`src/config.py -> CONTRACT_VERSION`)  
**Sorumlu:** Harun Avcı (Faz 1 — Sistem Mimarisi & Kontratlar)  
**Programatik Doğrulama:** `python -m src.contracts` (tanımlar: [src/contracts.py](../src/contracts.py))

Bu proje **Kontrat Yaklaşımı** ile yürütülür: modüller birbirine doğrudan kırılgan kod bağımlılıkları yerine `artifacts/` klasöründeki standart dosya çıktıları ve `src/engine.py` içindeki 4 deterministik sorgu yanıt şeması üzerinden bağlanır. İlk fazda temiz veri hazırlanırken diğer ekip üyeleri [data/sample/sample_train.json](../data/sample/sample_train.json) ve [data/sample/sample_test.json](../data/sample/sample_test.json) ile kendi modül iskeletlerini paralel olarak geliştirebilir.

---

## 1. Veri Akışı ve Modül Bağlantı Diyagramı

```text
data/raw/{train,test}.json
        │
        ▼  [Faz 1] src/preprocess.py (Abdurrahman Güzel)
artifacts/clean_{train,test}.json
        │
        ├──► [Faz 2] src/build_graphs.py (Harun Avcı)
        │         ├──► artifacts/bipartite.pkl        (G_bi)
        │         ├──► artifacts/projection_pmi.pkl   (G_proj, PPMI)
        │         └──► artifacts/recipe_sets.pkl      (recipe_id -> set)
        │
        ├──► [Faz 2] src/sna_metrics.py (İbrahim Gündoğmuş)
        │         ├──► artifacts/node_metrics.csv
        │         ├──► artifacts/louvain_clusters.json
        │         └──► artifacts/core_subgraph.graphml  ──► Gephi (visuals/gephi/)
        │
        ├──► [Faz 2] src/train_and_eval.py (İbrahim Gündoğmuş)
        │         ├──► artifacts/node2vec.kv
        │         └──► artifacts/cuisine_centroids.json
        │
        ├──► [Faz 2] src/engine.py (Harun Avcı + İbrahim Gündoğmuş)
        │         └──► [Faz 3] src/agent_tools.py & app.py (Muhammad Hamza İqbal)
        │
        └──► [Faz 3] src/eval.py (Abdurrahman Güzel)
                  └──► artifacts/eval_report.json
                            └──► [Faz 3] scripts/visualize.py & src/ui/analytics_tab.py (Beyzanur Tiril)
```

---

## 2. Ham Veri Profili ve 20 Kanonik Mutfak Listesi

Ham veri seti (`data/raw/`) üzerinde yapılan profil taraması:
- **`train.json`:** `39.774` tarif, `20` mutfak, `6.714` benzersiz ham malzeme, tarif başına `1–65` malzeme (medyan `10`), `22` tek malzemeli tarif, `5` tarifte tekrar eden malzeme girdisi.
- **`test.json`:** `9.944` tarif (`cuisine` etiketi yok), `4.484` benzersiz ham malzeme, `8` tek malzemeli tarif.
- **Paralel geliştirme örneklemi (`data/sample/`):**
  - `sample_train.json`: `200` tarif (`20` mutfak × `10` tarif, kenar-durum malzemeleri öncelikli, tekrarsız).
  - `sample_test.json`: `40` tarif (etiketsiz, tekrarsız).

**20 Kanonik Mutfak (`src/contracts.py -> CUISINES`):**
`brazilian`, `british`, `cajun_creole`, `chinese`, `filipino`, `french`, `greek`, `indian`, `irish`, `italian`, `jamaican`, `japanese`, `korean`, `mexican`, `moroccan`, `russian`, `southern_us`, `spanish`, `thai`, `vietnamese`.

---

## 3. 11 Artifact Dosyası Envanteri

| # | Dosya | Üretici (Sorumlu) | Tüketiciler | Faz | Doğrulayıcı (`src.contracts`) |
|---|---|---|---|---|---|
| 1 | `clean_train.json` | `src/preprocess.py` (Abdurrahman) | `build_graphs`, `train_and_eval`, `eval` | Faz 1 | `validate_clean_train` |
| 2 | `clean_test.json` | `src/preprocess.py` (Abdurrahman) | `engine`, `app` | Faz 1 | `validate_clean_test` |
| 3 | `bipartite.pkl` | `src/build_graphs.py` (Harun) | `engine` | Faz 2 | `validate_bipartite_graph` |
| 4 | `projection_pmi.pkl` | `src/build_graphs.py` (Harun) | `sna_metrics`, `train_and_eval`, `engine`, `eval` | Faz 2 | `validate_projection_graph` |
| 5 | `recipe_sets.pkl` | `src/build_graphs.py` (Harun) | `engine`, `eval` | Faz 2 | `validate_recipe_sets` |
| 6 | `node_metrics.csv` | `src/sna_metrics.py` (İbrahim) | `visualize`, `analytics_tab` | Faz 2 | `validate_node_metrics_csv` |
| 7 | `louvain_clusters.json` | `src/sna_metrics.py` (İbrahim) | `engine`, `analytics_tab` | Faz 2 | `validate_louvain_clusters` |
| 8 | `core_subgraph.graphml` | `src/sna_metrics.py` (İbrahim) | Gephi (`visuals/gephi/`) | Faz 2 | `validate_core_subgraph_graphml` |
| 9 | `node2vec.kv` | `src/train_and_eval.py` (İbrahim) | `engine`, `eval` | Faz 2 | `_validate_node2vec_kv` |
| 10 | `cuisine_centroids.json` | `src/train_and_eval.py` (İbrahim) | `engine`, `eval` | Faz 2 | `validate_cuisine_centroids` |
| 11 | `eval_report.json` | `src/eval.py` (Abdurrahman) | `visualize`, `analytics_tab` | Faz 3 | `validate_eval_report` |

---

## 4. Artifact Dosya Şemaları ve Matematiksel Tanımlar

### 4.1 `clean_train.json` (`list[TrainRecipe]`)
Her kayıt benzersiz `id: int` (`bool` değil), `CUISINES` içinde `cuisine: str`, boş olmayan ve aynı tarif içinde tekrarsız `ingredients: list[str]` içerir. Ham verideki 5 tekrarlı tarif deduplicate edilir.
```json
[
  {
    "id": 10259,
    "cuisine": "greek",
    "ingredients": ["romaine lettuce", "black olive", "grape tomato", "garlic", "feta cheese"]
  }
]
```

### 4.2 `clean_test.json` (`list[TestRecipe]`)
Etiketsiz (`cuisine` anahtarı **kesinlikle yok**) `9.944` temizlenmiş tarif listesi.
```json
[
  {
    "id": 18009,
    "ingredients": ["baking powder", "egg", "all-purpose flour", "raisin", "milk", "sugar"]
  }
]
```

### 4.3 `bipartite.pkl` (`G_bi`, `networkx.Graph`)
Tarif ve malzeme adlarının (ör. sayısal veya metin çakışmalarının) karışmaması için tarif düğümleri `recipe::<id>` ön eki (`RECIPE_NODE_PREFIX`) alır:
- **Tarif düğümleri:** `node_id = "recipe::<id>"`, `node_type="recipe"`, `bipartite=0`, `cuisine: str`
- **Malzeme düğümleri:** `node_id = "<kanonik_malzeme>"`, `node_type="ingredient"`, `bipartite=1`, `idf_weight: float`, `is_staple: bool`, `doc_freq: int`
- **Kenarlar:** Yalnızca tarif düğümü ile malzeme düğümü arasında (aynı tip düğümler arası kenar yasaktır); her kenar `weight = idf_weight` taşır.

**IDF ve Staple Matematiksel Kontratı (`N` = eğitim tarif sayısı):**
$$\text{idf}(i) = \ln\left(\frac{N + 1}{\text{df}(i) + 1}\right) + 1 \quad (> 0)$$
$$\text{is\_staple}(i) = \left(\frac{\text{df}(i)}{N} \ge 0.15\right) \quad (\texttt{STAPLE\_DOC\_FREQ\_RATIO = 0.15})$$

> **Faz 2 Gerçekleşen Çıktı (`src/build_graphs.py`):** `44.513` düğüm (`39.774` tarif + `4.739` malzeme), `423.516` kenar, `11` staple (`all-purpose flour`, `black pepper`, `butter`, `egg`, `garlic`, `olive oil`, `onion`, `salt`, `sugar`, `tomato`, `water`). `.pkl` dosyaları `.gitignore`'da olduğundan ekip üyeleri `python -m src.build_graphs` ile yerel ortamlarında (~5 sn) üretir.

### 4.4 `projection_pmi.pkl` (`G_proj`, `networkx.Graph`)
Malzeme–malzeme projeksiyon grafı. Louvain ve Node2Vec pozitif kenar ağırlığı gerektirdiği için yalnızca **PPMI (Positive PMI)** kenarları saklanır:
- **Düğümler:** Kanonik malzeme adları (`idf_weight: float > 0`, `is_staple: bool`, `doc_freq: int >= 1`).
- **Kenar Filtresi:** `cooccurrence >= 3` (`MIN_COOCCURRENCE_COUNT`) ve $\text{PMI}(u,v) > 0.0$ (`MIN_PMI_WEIGHT`).
- **Kenar Ağırlığı:**
$$\text{PMI}(u,v) = \log_2\left(\frac{P(u,v)}{P(u)\,P(v)}\right), \quad P(u) = \frac{\text{df}(u)}{N}, \quad P(u,v) = \frac{\text{cooccurrence}(u,v)}{N}$$
- **Kenar Nitelikleri:** `weight: float` (`= PMI(u,v) > 0`), `pmi: float`, `cooccurrence: int` (`>= 3`).

> **Faz 2 Gerçekleşen Çıktı (`src/build_graphs.py`):** `2.676` bağlı düğüm, `57.008` PPMI kenarı, yoğunluk `0.01593`, **tek bağlantılı bileşen (`components = 1`)**. Bu sayede `src/sna_metrics.py` içindeki `diameter` ve `average_shortest_path_length` doğrudan tüm `G_proj` üzerinde hesaplanabilir.

### 4.5 `recipe_sets.pkl` (`dict[int, RecipeSetEntry]`)
PPR öneri ve masked holdout testlerinde hızlı küme kesişimi/farkı için:
```python
{
    10259: {
        "cuisine": "greek",
        "ingredients": {"romaine lettuce", "black olive", "grape tomato", "garlic", "feta cheese"},
    }
}
```

### 4.6 `node_metrics.csv`
Tam sütun sırası (`NODE_METRICS_COLUMNS`):
```csv
ingredient,degree,weighted_degree,betweenness_centrality,clustering_coefficient,community_id,idf_weight,is_staple
garlic,1240,342.18,0.0412,0.285,2,2.68,True
```
- `degree`, `community_id`: `int >= 0`
- `clustering_coefficient`: `[0.0, 1.0]`
- `idf_weight`: `> 0.0`
- `is_staple`: `"True"` veya `"False"`

> **Faz 2 Gerçekleşen Çıktı (`src/sna_metrics.py`):** `2.676` satır, ters-PPMI mesafeli (`distance = 1 / PPMI`) Betweenness Centrality ile öne çıkan köprü malzemeler: `sugar` (`0.0367`), `olive oil` (`0.0303`), `butter` (`0.0269`), `water` (`0.0216`), `soy sauce` (`0.0215`), `salt` (`0.0195`).

### 4.7 `louvain_clusters.json` (`LouvainClustersArtifact`)
> **Faz 2 Gerçekleşen Çıktı:** `6` mutfak topluluğu (`modularity = 0.4589`, `diameter = 4`, `avg_shortest_path = 2.2584`, `density = 0.015928`) — Cajun/Güney ABD (`0`), Hint (`1`), Akdeniz/İtalyan (`2`), Doğu-Güneydoğu Asya (`3`), Meksika (`4`), Fırıncılık/Tatlı (`5`).
```json
{
  "node_to_community": {
    "garlic": 2,
    "olive oil": 2
  },
  "community_top_ingredients": {
    "2": ["garlic", "olive oil", "tomato", "oregano"]
  },
  "global_metrics": {
    "num_nodes": 2850,
    "num_edges": 42100,
    "density": 0.0104,
    "diameter": 6,
    "avg_shortest_path": 2.64,
    "modularity": 0.43,
    "num_communities": 12
  }
}
```

### 4.8 `core_subgraph.graphml`
Gephi üzerinde görselleştirme için en yüksek dereceli/ağırlıklı çekirdek alt graf (`CORE_SUBGRAPH_TOP_N = 300`).
- **Zorunlu Düğüm Nitelikleri (`CORE_SUBGRAPH_NODE_ATTRS`):** `label`, `community_id`, `degree`, `weighted_degree`, `betweenness_centrality`, `clustering_coefficient`, `idf_weight`, `is_staple`.
- **Zorunlu Kenar Nitelikleri:** `weight` (`> 0`).
- **Faz 2 Gerçekleşen Çıktı:** `300` düğüm, `13.847` kenar (`[VALID]`).

### 4.9 `node2vec.kv`
`gensim.models.KeyedVectors` veya Python 3.13 uyumlu pickle sözlüğü (`{"nodes": list[str], "vectors": ndarray}`, `2.676 × 64` L2-normalize) formatında kaydedilmiş malzeme gömme vektörleri. `src/contracts.py` ve `src/engine.py` her iki formatı da destekler; ikili dosya `.gitignore`'dadır (`python -m src.train_and_eval` ile ~25 sn içinde yerel üretilir).

### 4.10 `cuisine_centroids.json`
Anahtar kümesi tam olarak 20 mutfaktan (`CUISINES`) oluşan sözlük; tüm değerler aynı pozitif boyutta (`dim = 64`) sonlu float listesi olmalıdır (`[VALID]`).
```json
{
  "italian": [0.012, -0.045],
  "mexican": [-0.031, 0.088]
}
```

### 4.11 `eval_report.json` (`EvalReportArtifact`)
```json
{
  "dataset_stats": {
    "raw_train_recipes": 39774,
    "clean_train_recipes": 39774,
    "raw_test_recipes": 9944,
    "clean_test_recipes": 9944,
    "raw_unique_ingredients": 6714,
    "canonical_unique_ingredients": 2950
  },
  "masked_ingredient_holdout": {
    "precision_at_k": {"5": 0.0, "10": 0.0},
    "recall_at_k": {"5": 0.0, "10": 0.0}
  },
  "link_prediction": {
    "roc_auc": 0.0,
    "method": "adamic_adar",
    "num_test_edges": 0
  },
  "cuisine_prediction": {
    "accuracy": 0.0,
    "macro_f1": 0.0,
    "split": "85/15 stratified"
  }
}
```

---

## 5. `src/engine.py` 4 Deterministik Sorgu Fonksiyonu Kontratı

Tüm fonksiyonlar `src/agent_tools.py` (Gemini Function Calling) ve `app.py` (Streamlit) tarafından doğrudan kullanılabilmesi için JSON uyumlu `TypedDict` zarfları döndürür:

1. **`recommend_recipes(ingredients: list[str], top_k: int = 10) -> RecommendRecipesResponse`**
   - Dönüş: `{"query_ingredients": [...], "unknown_ingredients": [...], "recommendations": [{"recipe_id": int, "cuisine": str, "score": float, "matched_ingredients": [...], "missing_ingredients": [...], "coverage_ratio": float}], "warnings": [...]}`
2. **`find_contextual_substitutes(target_ingredient: str, context_ingredients: list[str], top_k: int = 5) -> ContextualSubstitutesResponse`**
   - Dönüş: `{"target_ingredient": str, "context_ingredients": [...], "unknown_ingredients": [...], "substitutes": [{"ingredient": str, "score": float, "context_pmi": float, "cooccurrence_penalty": float, "structural_similarity": float, "is_staple": bool}], "warnings": [...]}`
   - **Kenar Durum Kuralı:** `target="butter"`, `context=["chicken", "tomato paste", "tomato"]` sorgusunda birlikte kullanım cezası (`cooccurrence_penalty`) sayesinde `all-purpose flour` önerilmemelidir.
3. **`predict_recipe_profile(ingredients: list[str]) -> RecipeProfileResponse`**
   - Dönüş: `{"query_ingredients": [...], "unknown_ingredients": [...], "predicted_cuisine": str | None, "top_cuisines": [{"cuisine": str, "combined_score": float, "ppr_score": float, "louvain_score": float, "node2vec_score": float}], "dominant_communities": [int, ...], "warnings": [...]}`
4. **`build_recipe_blueprint(ingredients: list[str], target_cuisine: str | None = None) -> RecipeBlueprintResponse`**
   - Dönüş: `{"seed_ingredients": [...], "unknown_ingredients": [...], "target_cuisine": str | None, "suggested_additions": [{"ingredient": str, "score": float, "role": str, "is_staple": bool}], "reference_recipes": [...], "warnings": [...]}`

### Kenar Durum ve Hata Yönetimi Kuralı
- Ham kullanıcı girdileri önce `src.preprocess.clean_ingredient()` ile normalize edilir.
- Grafta bulunmayan malzemeler `unknown_ingredients` listesine eklenir; hiçbir geçersiz/boş girdide sistem istisna fırlatmaz, boş liste + açıklayıcı `warnings` mesajı döndürür.
- **Faz 2 Uygulama Notu (`src/engine.py` — 1. ve 2. Bölüm Tamamlandı):**
  - `recommend_recipes()` (Harun): SciPy seyrek sütun-stokastik matris üzerinde $\alpha = 0.85$ IDF-ağırlıklı PPR (`staple` teleport ölçeği `0.35`) + simetrik derece normalizasyonu ($\text{score}_r = x_r / \sqrt{|r|}$, ~95 ms/sorgu).
  - `find_contextual_substitutes()` (Harun): Sönümlenmiş mutfak eşlemeli kontrastif ikame sinyali + `G_proj` bağlam PPMI + yapısal kosinüs benzerliği + birlikte kullanım cezası ($\exp(-1.8\,\text{PPMI} - 4.0\,\text{excess})$). `butter` + `["chicken", "tomato paste", "tomato"]` sorgusunda `#1 olive oil` döner ve `all-purpose flour` elenir.
  - `predict_recipe_profile()` (İbrahim + Çapraz İnceleme): 3 sinyalli mutfak profili (`0.45` PPR + `0.40` Node2Vec centroid kosinüsü + `0.15` IDF-ağırlıklı gerçek $P(\text{cuisine}\mid\text{community})$ Louvain sinyali).
  - `build_recipe_blueprint()` (İbrahim + Çapraz İnceleme): Node2Vec mutfak centroid benzerliği + `G_proj` bağlam PPMI ile tamamlayıcı önerisi; `G_bi`'ye özel nadir malzemeler ve geçersiz `target_cuisine` girdileri için güvenli hata/uyarı yönetimi eklendi.

---

## 6. Faz Geçişi Doğrulama Komutu

Her faz sonunda (özellikle 15 dakikalık faz senkronizasyonu ve çapraz inceleme sırasında) üretilen çıktılar şu komutla doğrulanır:
```bash
python -m src.contracts
# Tüm 11 artifact üretildikten sonra sıkı kontrol için:
python -m src.contracts --strict
```
