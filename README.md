# Yemek Tarifi ve Malzeme Ağı Analizi — Sosyal Ağ Analizi (SNA) Projesi

5 kişilik proje ekibi tarafından yürütülen **Yemek Tarifi ve Malzeme Ağı Analizi** projesi; mimari tasarım, NLP ön işleme, bipartite/PMI graf modelleme, SNA merkezilik ve Louvain topluluk analizi, Node2Vec gömme uzayı, çevrimdışı değerlendirme, Gemini Function Calling tabanlı AI Şef ajan entegrasyonu ve Streamlit arayüzünden oluşur.

> **Temel Çalışma Kuralı (Kontrat Yaklaşımı):** Modüller birbirine doğrudan kod bağımlılığı yerine `artifacts/` klasöründeki standart çıktılar üzerinden bağlanır. Ayrıntılı şema tanımları için [artifacts/SCHEMA.md](artifacts/SCHEMA.md) dosyasına bakın. Plan dokümanı: [docs/SNA Projesi 5 Kişilik İş Bölümü ve Uygulama Planı.pdf](docs/SNA%20Projesi%205%20Ki%C5%9Filik%20%C4%B0%C5%9F%20B%C3%B6l%C3%BCm%C3%BC%20ve%20Uygulama%20Plan%C4%B1.pdf).

---

## Klasör Yapısı

```text
.
├── app.py                          # Streamlit ana uygulama giriş noktası
├── requirements.txt                # Proje Python bağımlılıkları
├── .env.example                    # Ortam değişkeni şablonu (GEMINI_API_KEY)
├── .gitignore
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py                   # Merkezi dosya, sürüm ve eşik sabitleri
│   ├── contracts.py                # TypedDict şemaları ve artifact doğrulayıcıları
│   ├── preprocess.py               # NLP temizleme hattı ve clean_ingredient()
│   ├── build_graphs.py             # Bipartite (G_bi), PMI projeksiyon (G_proj), IDF/staple
│   ├── sna_metrics.py              # SNA metrikleri, Louvain, core_subgraph.graphml
│   ├── train_and_eval.py           # Node2Vec eğitimi, mutfak centroid'leri, Adamic-Adar
│   ├── engine.py                   # PPR öneri, bağlamsal ikame, profil tahmini, tarif iskeleti
│   ├── eval.py                     # Holdout P@K/R@K, Link Prediction ROC-AUC, Mutfak Acc/F1
│   ├── agent_tools.py              # Gemini API function calling araçları ve AI Şef ajanı
│   └── ui/
│       ├── __init__.py
│       └── analytics_tab.py        # Streamlit "Ağ Özeti & Topluluklar" sekmesi
├── scripts/
│   └── visualize.py                # Derece dağılımı, merkezilik ve değerlendirme grafikleri
├── tests/
│   ├── __init__.py
│   ├── test_contracts.py           # Faz 1 kontrat şeması ve örnek veri testleri
│   ├── test_faz2_harun.py          # Faz 2 graf oluşturucu ve PPR/ikame motoru testleri
│   └── test_e2e.py                 # Uçtan uca arayüz ve kenar durum testleri
├── data/
│   ├── raw/                        # Ham train.json ve test.json veri seti
│   └── sample/
│       ├── sample_train.json       # 200 tarif (20 mutfak x 10) paralel geliştirme örneklemi
│       └── sample_test.json        # 40 tarif etiketsiz paralel geliştirme örneklemi
├── artifacts/
│   └── SCHEMA.md                   # Modüller arası dosya kontratları
├── visuals/
│   ├── gephi/                      # Gephi görselleştirme çıktıları
│   └── figures/                    # Python/Matplotlib/Seaborn grafikleri
└── docs/
    ├── SNA Projesi 5 Kişilik İş Bölümü ve Uygulama Planı.pdf
    ├── test_report.md              # Uçtan uca QA test raporu şablonu
    └── report/                     # Ortak rapor ve sunum dosyaları
```

---

## 5 Kişilik Ekip İş Bölümü

| Ekip Üyesi | Ana Alan | Dosyalar | Çıktılar | Çapraz İnceleme |
|---|---|---|---|---|
| **1. Harun Avcı** | Sistem Mimarisi, Graf & Öneri/İkame Matematiği | `src/config.py`, `src/contracts.py`, `src/build_graphs.py`, `src/engine.py` (PPR & İkame) | `artifacts/SCHEMA.md`, `data/sample/*`, `bipartite.pkl`, `projection_pmi.pkl`, `recipe_sets.pkl` | İbrahim'in metrik ve Node2Vec çıktıları |
| **2. İbrahim Gündoğmuş** | SNA Metrikleri, Graf Öğrenme & Profil Tahmini | `src/sna_metrics.py`, `src/train_and_eval.py`, `src/engine.py` (Profil & İskelet) | `node_metrics.csv`, `louvain_clusters.json`, `core_subgraph.graphml`, `node2vec.kv`, `cuisine_centroids.json` | Hamza'nın AI Agent araç bağlantıları |
| **3. Abdurrahman Güzel** | Veri/NLP Ön İşleme & Model Değerlendirme Testleri | `src/preprocess.py`, `src/eval.py` | `clean_train.json`, `clean_test.json`, `eval_report.json` | Harun'un graf ve ikame çıktıları |
| **4. Muhammad Hamza İqbal** | Arayüz Çekirdeği & AI Agent Entegrasyonu | `src/agent_tools.py`, `app.py` | Çalışan Streamlit + Gemini Function Calling uygulaması | Beyzanur'un analitik sekmesi ve görselleri |
| **5. Beyzanur Tiril** | Ağ Görselleştirme, Arayüz Analitiği & Uçtan Uca Test | `src/ui/analytics_tab.py`, `scripts/visualize.py`, `tests/test_e2e.py` | Gephi grafikleri, Analitik Sekme, `docs/test_report.md` | Abdurrahman'ın NLP temizliği ve test skorları |

---

## Faz Bazlı İş Akışı

- **Faz 1 — Kontrat & Temiz Veri (`TAMAMLANDI`):** Harun mimari klasör iskeletini, `src/contracts.py` ve `artifacts/SCHEMA.md` kontratlarını açtı; Abdurrahman `src/preprocess.py` ile temizlenmiş `clean_train.json` (`39.774` tarif, `4.739` kanonik malzeme) ve `clean_test.json` (`9.944` tarif) dosyalarını üretti.
- **Faz 2 — Matematiksel Çekirdek (`TAMAMLANDI — 11/11 Artifact [VALID]`):** Harun `src/build_graphs.py` (`bipartite.pkl`, `projection_pmi.pkl`, `recipe_sets.pkl`) ve `src/engine.py` 1. bölümü (derece-normalize IDF-PPR öneri + bağlamsal ikame) tamamladı; İbrahim `src/sna_metrics.py` (`node_metrics.csv`, `louvain_clusters.json`, `core_subgraph.graphml`), `src/train_and_eval.py` (`node2vec.kv`, `cuisine_centroids.json`) ve `src/engine.py` 2. bölümü (`predict_recipe_profile`, `build_recipe_blueprint`) tamamladı ve çapraz inceleme düzeltmeleri doğrulandı.
- **Faz 3 — Test, Görselleştirme & Arayüz (`BAŞLAMAYA HAZIR`):** Abdurrahman `eval.py` erken baseline raporunu gerçek `projection_pmi.pkl` ve `engine.py` ile günceller; Beyzanur `core_subgraph.graphml` ve `node_metrics.csv` üzerinden Gephi/Python görsellerini ve analitik sekmeyi hazırlar; Hamza Gemini Agent ve Streamlit uygulamasını ayağa kaldırır.
- **Faz 4 — Uçtan Uca Kontrol & Ortak Rapor:** Beyzanur sistemi gerçek senaryolarla test eder (`tests/test_e2e.py`, `docs/test_report.md`); hatalar kapatılır ve ekip ortak raporu tamamlar.

---

## Kurulum ve Çalıştırma

### 1. Ortam Kurulumu
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

`.env.example` dosyasını `.env` olarak kopyalayıp kendi Gemini API anahtarınızı ekleyin:
```bash
copy .env.example .env
```

### 2. Kontrat Doğrulama ve Birim Testleri
```bash
python -m src.contracts
python -m unittest discover -s tests -p "test_contracts.py" -v
python -m unittest discover -s tests -p "test_faz2_harun.py" -v
```

### 3. Veri ve Modelleme Hattı (Faz 1–3)
> **Not:** `artifacts/*.pkl` ve `artifacts/*.kv` ikili dosyaları `.gitignore` ile hariç tutulur; yerel ortamda `python -m src.build_graphs` (~5 sn) ve `python -m src.train_and_eval` (~25 sn) çalıştırılarak üretilir. Metin/XML çıktıları (`clean_*.json`, `node_metrics.csv`, `louvain_clusters.json`, `core_subgraph.graphml`, `cuisine_centroids.json`, `eval_report.json`) doğrudan repoda paylaşılır.
```bash
python -m src.preprocess
python -m src.build_graphs
python -m src.sna_metrics
python -m src.train_and_eval
python -m src.eval
python -m scripts.visualize
```

### 4. Arayüz ve Testler
```bash
streamlit run app.py
pytest -v
```
