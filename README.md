# FlavorGraph — Yemek Tarifi ve Malzeme Ağı Analizi (BMI4150 SNA Projesi)

5 kişilik proje ekibi tarafından yürütülen **FlavorGraph** projesi; [Kaggle / Yummly *What's Cooking?*](https://www.kaggle.com/competitions/whats-cooking) veri setindeki **39.774 etiketli eğitim** ve **9.944 etiketsiz test** tarifini çift katmanlı bir karmaşık ağ olarak modeller. NLP kanonikleştirme, iki parçalı (`G_bi`) ve PPMI ağırlıklı (`G_proj`) çizge inşası, Küçük Dünya (Small-World) doğrulaması, Louvain topluluk analizi, deterministik 64B Node2Vec gömme uzayı, derece-normalize IDF-PPR önerisi, üç katmanlı bağlamsal/bağlamsız ikame, sızıntısız 85/15 çevrimdışı değerlendirme, çok dilli Gemini Function Calling AI Şef ve 7 sekmeli etkileşimli Streamlit uygulamasından oluşur.

> **Kontrat Yaklaşımı:** Modüller birbirine kırılgan kod bağımlılıkları yerine `artifacts/` altındaki 11 doğrulanmış sözleşme çıktısı ve `src/engine.py` içindeki 4 deterministik JSON sorgu fonksiyonu üzerinden bağlanır. Şema ayrıntıları: [artifacts/SCHEMA.md](artifacts/SCHEMA.md).

---

## Temel Ağ ve Değerlendirme Sonuçları (`seed = 42`)

| Kategori | Metrik | Değer |
|---|---|---|
| **Veri & NLP** | Eğitim / Test Tarifleri · Mutfaklar · Kanonik Malzeme | `39.774` / `9.944` · `20` · `6.714 → 4.738` (`−%29,4`) |
| **İki Parçalı Çizge (`G_bi`)** | Düğüm · IDF Ağırlıklı Kenar · Temel Malzeme (`≥ %15`) | `44.512` · `423.514` · `11` staple |
| **PPMI Projeksiyonu (`G_proj`)** | Düğüm · Kenar (`c ≥ 3, PMI > 0`) · Yoğunluk | `2.675` *(tek bağlı bileşen)* · `56.941` · `0,0159` |
| **Küçük Dünya Kanıtı (Hafta 12)** | Kümeleme `⟨c⟩` · Ort. Yol `L` (Çap `D`) · İndeks `σ` | `0,6253` *(39,2× ER)* · `2,26` (`D=4`) · **`σ = 43,1 ≫ 1`** |
| **Topluluk Yapısı (Louvain)** | Modülerlik `Q` · Topluluk Sayısı | **`Q = 0,4624`** *(ER: `0,136`)* · `6` ana aile + `1` mikro-küme |
| **Sızıntısız 85/15 Değerlendirme** | Bağlantı Tahmini (Adamic–Adar) `ROC-AUC` | **`0,9554`** *(rastgele: `0,500`)* |
| **Sızıntısız 85/15 Değerlendirme** | Mutfak Sınıflandırma (20 sınıf, 3 sinyal) `Acc` / `Macro-F1` | **`%61,49`** *(12,3× rastgele)* / **`0,5094`** |
| **Sızıntısız 85/15 Değerlendirme** | Maskelenmiş Malzeme Testi (IDF-PPR) `Recall@10` / `Recall@5` | **`%41,05`** *(~195× rastgele)* / **`%30,95`** |
| **Otomatik Kalite Güvencesi** | Çevrimdışı Regresyon Testleri (`pytest`) | **`31 / 31 PASS`** |

---

## 7 Sekmeli Etkileşimli Streamlit Uygulaması (`app.py`)

1. **Network Overview:** Seçilebilir mutfak ön ayarları üzerinde canlı `G_bi` (iki parçalı) ↔ `G_proj` (PPMI projeksiyonu) yan yana mimari demosu.
2. **Full Graph Explorer:** Harici bağımlılık gerektirmeyen **60 FPS** HiDPI HTML5 `<canvas>` üzerinde **tüm 2.675 düğüm ve 56.941 kenarı** kapsayan tam ölçekli ağ gezgini — imleç odaklı akıcı **Zoom In / Zoom Out** (`0.45×–18×`), sürükleme, 4 yerleşim arası animasyonlu geçiş (*Lezzet Galaksisi, Louvain Kümeleri, Köprü Hiyerarşisi, 20 Mutfaklı Bipartite Evren*), parlayan PPMI enerji parçacıkları, **🎬 Otomatik Tur**, 2.675 malzeme arama, canlı **⚡ Küçük Dünya En Kısa Yol (BFS)** lazer animasyonu ve Koyu Uzay / Açık Projeksiyon tema anahtarı.
3. **Recipe Recommendation:** Derece-normalize IDF-PPR (`α = 0,85`, temel malzeme `×0,35` sönümleme, `deg^0.5` ölçekleme) ile odaklı tarif önerisi ve canlı alt çizge.
4. **Ingredient Substitution:** Tamamlayıcı tuzağını (`butter → all-purpose flour`, `%97,6` üstel ceza) ve bağlamsız gürültüyü (Mutfak-İçi Karşı-Olgusal İkiz Eşleme) çözen 3 modlu ikame motoru, canlı ego-grafik ve 4 tek tıkla kenar durumu ön ayarı.
5. **Cuisine Proximity:** Elle malzeme girişi veya `9.944` etiketsiz test tarifinin tamamı üzerinde 3 sinyalli (`0,45 PPR + 0,40 Node2Vec + 0,15 P(mutfak|topluluk)`) mutfak profili ve 2B PCA konumu.
6. **AI Chef:** Her dilde soru anlayıp yanıtlayabilen, araç çağrısı öncesinde malzeme ve mutfak adlarını zorunlu olarak İngilizce kanonik adlarına çeviren Google Gemini Function Calling sohbeti ve her yanıt altında açılır **Graph Tools Used** JSON denetim izi.
7. **Network Analytics:** Küresel SNA metrikleri, 85/15 çevrimdışı değerlendirme grafikleri, etkileşimli çekirdek alt çizge, Louvain topluluk kırılımı, derece/merkezilik dağılımları ve yüksek çözünürlüklü Gephi haritaları.

---

## Klasör Yapısı

```text
.
├── app.py                          # 7 sekmeli projeksiyona hazır Streamlit uygulaması
├── requirements.txt                # Python bağımlılıkları
├── .env.example                    # Ortam değişkeni şablonu (GEMINI_API_KEY)
├── .streamlit/config.toml          # Projeksiyona uygun açık tema ayarları
├── README.md
├── src/
│   ├── config.py                   # Merkezi dosya, sürüm ve eşik sabitleri
│   ├── contracts.py                # TypedDict şemaları ve 11 artifact doğrulayıcısı
│   ├── preprocess.py               # NLP kanonikleştirme hattı (clean_ingredient)
│   ├── build_graphs.py             # Bipartite (G_bi), PPMI projeksiyon (G_proj), IDF/staple
│   ├── sna_metrics.py              # SNA metrikleri, ters-PPMI arasındalık, Louvain, GraphML
│   ├── train_and_eval.py           # Deterministik 64B Node2Vec (PPMI-SVD), mutfak merkezleri
│   ├── engine.py                   # IDF-PPR öneri, 3 katmanlı ikame, 3 sinyalli profil, blueprint
│   ├── eval.py                     # Sızıntısız 85/15 çevrimdışı değerlendirme protokolü
│   ├── agent_tools.py              # Çok dilli Gemini Function Calling araçları ve AI Şef ajanı
│   └── ui/
│       ├── network_viz.py          # Projeksiyona hazır Plotly ağ ve grafik üreticileri
│       ├── full_graph_explorer.py  # 60 FPS animasyonlu tam ağ (2.675 düğüm / 56.941 kenar) gezgini
│       └── analytics_tab.py        # Streamlit "Network Analytics" 3 alt-sekmeli paneli
├── scripts/
│   └── visualize.py                # Derece dağılımı, merkezilik ve değerlendirme PNG grafikleri
├── tests/
│   ├── test_contracts.py           # 14 kontrat şeması ve artifact testi
│   ├── test_faz2_harun.py          # 8 graf oluşturucu ve motor (PPR/ikame/profil/blueprint) testi
│   └── test_e2e.py                 # 9 uçtan uca Streamlit AppTest, Full Graph ve kenar durum testi
├── data/
│   ├── raw/                        # Ham Kaggle train.json (39.774) ve test.json (9.944)
│   └── sample/                     # 200 eğitim + 40 test paralel geliştirme örneklemi
├── artifacts/
│   ├── SCHEMA.md                   # Modüller arası dosya ve fonksiyon kontratları
│   └── *.json / *.csv / *.graphml  # Paylaşılan metin/XML çıktıları (.pkl/.kv yerel üretilir)
├── visuals/
│   ├── gephi/                      # Gephi yüksek çözünürlüklü Louvain ve köprü haritaları
│   └── figures/                    # Matplotlib analiz grafikleri
└── docs/
    ├── test_report.md              # Uçtan uca QA ve regresyon test raporu (31/31 PASS)
    └── report/
        ├── FlavorGraph_Report.pdf                         # 18 sayfalık akademik dönem projesi raporu
        ├── FlavorGraph_Presentation2.pdf                  # 21 slaytlık final sunumu (PDF)
        ├── FlavorGraph_Presentation2.pptx                 # 21 slaytlık düzenlenebilir PowerPoint
        └── FlavorGraph_Presentation2_Savunma_Rehberi.pdf  # 5 konuşmacılık savunma ve jüri S&C rehberi
```

---

## 5 Kişilik Ekip İş Bölümü ve Faz Durumu

| Ekip Üyesi | Ana Alan | Temel Dosyalar | Çapraz İnceleme |
|---|---|---|---|
| **1. Harun Avcı** | Sistem Mimarisi, Graf & Öneri/İkame Matematiği | `src/config.py`, `src/contracts.py`, `src/build_graphs.py`, `src/engine.py` (PPR & İkame) | İbrahim'in metrik ve Node2Vec çıktıları |
| **2. İbrahim Gündoğmuş** | SNA Metrikleri, Graf Öğrenme & Profil Tahmini | `src/sna_metrics.py`, `src/train_and_eval.py`, `src/engine.py` (Profil & Blueprint) | Hamza'nın AI Agent araç bağlantıları |
| **3. Abdurrahman Güzel** | Veri/NLP Ön İşleme & Sızıntısız 85/15 Değerlendirme | `src/preprocess.py`, `src/eval.py` | Harun'un graf ve ikame çıktıları |
| **4. Muhammad Hamza İqbal** | Arayüz Çekirdeği & Çok Dilli AI Agent Entegrasyonu | `src/agent_tools.py`, `app.py` | Beyzanur'un analitik sekmesi ve görselleri |
| **5. Beyzanur Tiril** | Ağ Görselleştirme, Analitik Sekmesi & Uçtan Uca QA | `src/ui/*`, `scripts/visualize.py`, `tests/test_e2e.py`, `docs/test_report.md` | Abdurrahman'ın NLP temizliği ve test skorları |

- **Faz 1 — Kontrat & NLP Ön İşleme (`TAMAMLANDI`):** 11 kontrat doğrulayıcısı ve `6.714 → 4.738` kanonik malzeme temizliği.
- **Faz 2 — Çizgeler, SNA & Motor (`TAMAMLANDI`):** `G_bi`, `G_proj`, ters-PPMI arasındalık, Louvain (`Q = 0,4624`), 64B Node2Vec, IDF-PPR, 3 katmanlı ikame, 3 sinyalli profil ve tarif taslağı.
- **Faz 3 — Sızıntısız Değerlendirme, Görselleştirme & Çok Dilli AI Chef (`TAMAMLANDI`):** 85/15 doğrulama (`eval_report.json`), Gephi haritaları, 7 sekmeli Streamlit uygulaması ve animasyonlu `Full Graph Explorer`.
- **Faz 4 — Uçtan Uca QA, Rapor & Sunum (`TAMAMLANDI`):** `31 / 31` otomatik test, 18 sayfalık akademik rapor, 21 slaytlık sunum (PDF/PPTX) ve savunma rehberi.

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

`.env.example` dosyasını `.env` olarak kopyalayıp (AI Chef sekmesi için) kendi Gemini API anahtarınızı ekleyin *(API anahtarı olmadan da diğer 6 sekme çevrimdışı %100 çalışır)*:
```bash
copy .env.example .env
```

### 2. Veri ve Modelleme Hattını Yeniden Üretme
> **Not:** `artifacts/*.pkl` ve `artifacts/*.kv` ikili dosyaları `.gitignore` ile hariç tutulur; yerel ortamda aşağıdaki komutlarla deterministik olarak (`seed = 42`) üretilir (`build_graphs` ~5 sn, `train_and_eval` ~25 sn).
```bash
python -m src.preprocess
python -m src.build_graphs
python -m src.sna_metrics
python -m src.train_and_eval
python -m src.eval
python -m scripts.visualize
python -m src.contracts
```

### 3. Uygulamayı Başlatma ve Testleri Çalıştırma
```bash
streamlit run app.py
python -B -m pytest -v
```
