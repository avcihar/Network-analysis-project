# Uçtan Uca Kalite Kontrol ve Test Raporu

**Grup:** Group 1 — Network Benders  
**Sorumlu:** Beyzanur Tiril (Kalite Kontrol & Kenar Durum Testleri)  
**Test Tarihi:** `2026-12-28`  
**Test Edilen Durum:** Final Sürüm — 7 Sekmeli Streamlit Uygulaması, Animasyonlu Full Graph Explorer, Çok Dilli AI Chef & 31/31 Otomatik Test

---

## 1. Arayüz Akışı Test Matrisi

| # | Senaryo / Sekme | Girdi | Beklenen Davranış | Gözlenen Sonuç | Durum (`PASS`/`FAIL`) | İlgili Modül Sahibi |
|---|---|---|---|---|---|---|
| 1 | Ağ Genel Bakışı (`Network Overview`) | Mutfak ön ayarları + Resample | Yan yana `G_bi` (iki parçalı) ↔ `G_proj` (PPMI) projeksiyon grafikleri ve KPI kartları yüklenir | `39.774` tarif, `4.738` malzeme, `423.514` bipartite kenar, `56.941` PPMI kenar ve köprü düğümler doğru çizildi | `PASS` | Harun Avcı / Beyzanur Tiril |
| 2 | Tam Ağ Gezgini (`Full Graph Explorer`) | Tüm `G_proj` + `G_bi` evreni | `2.675` düğüm, `56.941` kenar ve `20` mutfak HTML5 `<canvas>` üzerinde zoom/pan/morph/BFS ve Otomatik Tur ile hatasız render edilir | `prepare_full_graph_payload()` ve `build_full_graph_html()` doğrulandı; Chrome headless görsel QA (1400×820) + `test_e2e.py` geçti | `PASS` | Beyzanur Tiril / Harun Avcı |
| 3 | Tarif Önerisi (Standart) | `["garlic", "tomato", "olive oil"]` | Derece-normalize IDF-PPR ile odaklı tarifler, okunabilir bilimsel skorlar ve alt çizge döner | `#15620` (`8.97e-06`), `#25172` (`8.92e-06`), `#22899` (`8.88e-06`, Italian) döndü; `Graph Score` `:.8e` biçiminde net ayrışıyor | `PASS` | Harun Avcı / Muhammad Hamza İqbal |
| 4 | Bağlam Duyarlı İkame (Tuzlu & Fırıncılık) | Hedef: `butter`, Bağlam: `["chicken", "tomato paste", "tomato"]` ve `["all-purpose flour", "sugar", "egg"]` | `all-purpose flour` tamamlayıcı tuzağına düşmeden bağlama uygun yağ ikamesi önerilir | Tuzlu bağlamda `#1 olive oil (0.392)`, `#2 oregano (0.172)`, `#3 red bell pepper (0.145)` (`all-purpose flour` elendi); fırıncılıkta `#1 vegetable oil (2.375)` | `PASS` | Harun Avcı |
| 5 | Bağlamsız İkame (Counterfactual Twins) | Hedef: `butter`, Bağlam: `[]` | Mutfak-içi karşı-olgusal ikiz eşleme ile `black pepper` ve `all-purpose flour` olmadan gerçek yağ ikameleri gelir | `#1 vegetable oil (0.237)`, `#2 olive oil (0.029)`, `#3 mayonnaise (0.008)` döndü; 8+ gıda kategorisinde tutarlı sonuç | `PASS` | Harun Avcı |
| 6 | Eksik / Geçersiz Malzeme Girişi | `["", "bilinmeyen_urun_123"]` | Uygulama çökmez, tekil ve anlaşılır uyarı gösterir | Çökmedi; `show_warnings()` Türkçe/İngilizce tekilleştirme sonrası tek uyarı kutusu gösterdi (`len(app.warning) == 1`) | `PASS` | Muhammad Hamza İqbal |
| 7 | `test.json` Mutfak Yakınlık Testi | `clean_test.json` seçicisi (`9.944` tarif) + elle giriş | 3 sinyalli (PPR + Louvain + Node2Vec) mutfak profili, çubuk grafik ve 2B PCA gösterilir | Test seçicisi, 3 sinyalli kırılım ve 2B PCA haritası `AppTest` ile doğrulandı | `PASS` | İbrahim Gündoğmuş / Muhammad Hamza İqbal |
| 8 | Çok Dilli AI Şef Sohbeti (Function Calling) | Türkçe (`"tavuk yumurta yoğurt var butter yok..."`) ve Almanca (`"Ich habe Hähnchen, Tomaten und Knoblauch..."`) sorgular | Herhangi bir dildeki malzeme/mutfak adlarını araç çağrısı öncesinde İngilizce kanonik adlarına çevirir, ilgili tüm araçları çağırır ve kullanıcının dilinde JSON kanıt iziyle yanıt verir | Türkçe sorgu `['chicken', 'egg', 'yogurt']`, `target_cuisine='italian'` (`unknown_ingredients: []`) ile 3 araç çağırdı; Almanca sorgu `['chicken', 'tomato', 'garlic']` (`unknown_ingredients: []`) ile `#1 olive oil` döndü; `dispatch_tool_call(..., top_k=3.0)` ve `st.form` geçti | `PASS` | Muhammad Hamza İqbal |
| 9 | Ağ Analitiği Sekmesi (`Network Analytics`) | Sekme açılışı + 3 alt sekme | `node_metrics.csv`, `louvain_clusters.json`, `eval_report.json`, çekirdek alt çizge ve Gephi haritaları yüklenir | `2.675` düğüm, `7` topluluk (`modularity=0.4624`), sızıntısız 85/15 metrikleri, etkileşimli alt çizge ve Gephi haritaları yüklendi | `PASS` | Beyzanur Tiril |

---

## 2. Kapatılan Kritik Kenar Durumları ve Düzeltmeler

| Alan | Gözlenen Sorun | Uygulanan Çözüm ve Doğrulama | İlgili Üye | Durum |
|---|---|---|---|---|
| **Test seçicisi ve skor görünürlüğü** | `test.json` seçicisi arayüzde yoktu; küçük PPR skorları (`0.000009`) ayırt edilemiyordu; bilinmeyen malzeme uyarısı iki kez görünüyordu | `Cuisine Proximity` sekmesine `9.944` tariflik `clean_test.json` seçicisi eklendi; skorlar `:.8e` bilimsel biçime alındı; `show_warnings()` tek uyarı kutusu üretecek şekilde tekilleştirildi | Muhammad Hamza İqbal | `CLOSED` |
| **Yazım hatası düğüm ayrışması** | `mayonaise` (781) kaydı `mayonnaise` (141) düğümünden ayrı duruyordu | `src/preprocess.py` eşanlamlı haritasına `"mayonaise": "mayonnaise"` eklendi ve tüm boru hattı yeniden çalıştırıldı (`mayonaise = 0`, toplam `4.738` kanonik malzeme) | Abdurrahman Güzel | `CLOSED` |
| **Değerlendirme sızıntısı** | İlk çevrimdışı değerlendirme canlı motor yerine ayrı temel yöntemleri ölçüyordu | `src/eval.py` %85/%15 tabakalı ve sızıntısız gerçek IDF-PPR holdout (`Recall@10 = %41,05`), Adamic–Adar (`ROC-AUC = 0,9554`) ve 3 sinyalli mutfak tahminine (`Acc = %61,49`, `Macro-F1 = 0,5094`) geçirildi | Abdurrahman Güzel | `CLOSED` |
| **Bağlamsız ikame gürültüsü** | Boş bağlamda (`[]`) `butter` yerine ilk sırada `black pepper` öneriliyordu | `src/engine.py` içine Mutfak-İçi İki Parçalı Karşı-Olgusal İkiz Eşleme (`k = 6`, `S ≥ 0,35`) eklendi; bağlamsız `butter` → `#1 vegetable oil`, `#2 olive oil` (`test_graph_and_engine.py` ve `test_e2e.py` ile doğrulandı) | Harun Avcı | `CLOSED` |
| **Ters arasındalık, düz Louvain & nadir düğüm** | NetworkX arasındalık PPMI'yı maliyet sanıyordu; eski Louvain skoru sabit skaler dönüyordu; `G_bi`-özel düğümler blueprint'te `KeyError` veriyordu | `distance = 1 / PPMI` dönüşümü, gerçek IDF ağırlıklı `P(mutfak \| topluluk)`, güvenli sözlük yedekleri ve 20 mutfak beyaz liste uyarısı eklendi | İbrahim Gündoğmuş | `CLOSED` |
| **LLM parametre tipi & UI düzeni** | Gemini Protobuf `top_k = 3.0` ondalıklı gönderiyordu; `st.chat_input` sekmeler dışına taşıyordu; kırık yerel symlink'ler repoya girmişti | `dispatch_tool_call()` içine katı float→int dönüşümü, `st.form` sohbet kutusu, `width="stretch"` uyumu ve `.gitignore` temizliği eklendi | Muhammad Hamza İqbal | `CLOSED` |
| **Çok dilli AI Şef araç çevirisi** | Türkçe sorularda Gemini araçlara ham Türkçe kelimeler (`tavuk`, `yumurta`) gönderdiği için bu malzemeler `unknown_ingredients` olarak eleniyordu | `src/agent_tools.py` araç şemaları ve sistem talimatı herhangi bir dilden İngilizce kanonik adlara zorunlu çeviri + çoklu araç çağrısı yapacak şekilde güncellendi; canlı Türkçe ve Almanca testlerde `unknown_ingredients = []` doğrulandı | Muhammad Hamza İqbal | `CLOSED` |

---

## 3. Otomatik Test Özeti (`pytest`)

- Kontrat ve Veri Şeması Testleri (`tests/test_contracts.py`): `14 / 14 PASS`
- Graf ve Öneri/İkame/Profil Motoru Testleri (`tests/test_graph_and_engine.py`): `8 / 8 PASS`
- Uçtan Uca Arayüz, Full Graph Explorer & Regresyon Testleri (`tests/test_e2e.py`): `9 / 9 PASS`
- **Toplam:** **`31 / 31 PASS`** (`python -B -m pytest -p no:cacheprovider -v`)
