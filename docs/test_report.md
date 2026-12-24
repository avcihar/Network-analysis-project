# Uçtan Uca Kalite Kontrol ve Test Raporu

**Sorumlu:** Beyzanur Tiril (Kalite Kontrol & Kenar Durum Testleri)  
**Test Tarihi:** `2026-12-23`  
**Test Edilen Durum:** Faz 1–3 Tüm Bug Düzeltmeleri Sonrası (`BUG-001`..`BUG-007` tamamı kapatıldı)

---

## 1. Arayüz Akışı Test Matrisi

| # | Senaryo / Sekme | Girdi | Beklenen Davranış | Gözlenen Sonuç | Durum (`PASS`/`FAIL`) | İlgili Modül Sahibi |
|---|---|---|---|---|---|---|
| 1 | Tarif Önerisi (Standart) | `["garlic", "tomato", "olive oil"]` | IDF-PPR skoruna göre anlamlı tarifler ve okunabilir skor döner | `#15620`, `#25172`, `#22899` (italian) döndü; `Graph Score` bilimsel gösterimle (`:.8e`) ayrışıyor | `PASS` | Harun Avcı / Muhammad Hamza İqbal |
| 2 | Bağlam Duyarlı İkame (Kritik Kenar Durum) | Hedef: `butter`, Bağlam: `["chicken", "tomato paste", "tomato"]` | `all-purpose flour` hatasına düşmeden uygun yağ ikamesi önerilir | `#1 olive oil`, `#2 basil`, `#3 oregano`; `all-purpose flour` listede yok | `PASS` | Harun Avcı |
| 3 | Eksik / Geçersiz Malzeme Girişi | `["", "bilinmeyen_urun_123"]` | Uygulama çökmez, tekil ve anlaşılır uyarı gösterir | Çökmedi; `show_warnings()` Türkçe/İngilizce tekilleştirme sonrası tek uyarı kutusu gösterdi | `PASS` | Muhammad Hamza İqbal |
| 4 | `test.json` Mutfak Yakınlık Testi | `clean_test.json` seçicisi + elle giriş | 3 sinyalli (PPR + Louvain + Node2Vec) mutfak profili ve yakınlık skorları gösterilir | "Select recipe from test dataset" seçicisi + 3-sinyal karşılaştırma grafiği `AppTest` ile doğrulandı | `PASS` | İbrahim Gündoğmuş / Muhammad Hamza İqbal |
| 5 | AI Şef Sohbeti (Function Calling) | Doğal dilde tarif / ikame sorusu | `st.form` ile sekme içinde kalır, araç çağrıları float `top_k` destekler | Form gönderimi ve `dispatch_tool_call(..., top_k=3.0)` geçti; canlı Gemini yanıtı için `GEMINI_API_KEY` gerekli (anahtar yokken çökmeden uyarı veriyor) | `PENDING` *(canlı API anahtarı)* | Muhammad Hamza İqbal |
| 6 | Ağ Özeti & Topluluklar Sekmesi | Sekme açılışı | `node_metrics.csv`, `louvain_clusters.json`, `eval_report.json` ve görseller yüklenir | `2.675` düğüm, `7` topluluk (`modularity=0.4624`), gerçek model değerlendirme metrikleri, Python grafikleri ve Gephi haritaları yüklendi | `PASS` | Beyzanur Tiril |

---

## 2. Bulunan Hatalar ve Çözüm Takibi

| Hata ID | Açıklama | Tekrar Üretme Adımları | Atanan Üye | Durum |
|---|---|---|---|---|
| `BUG-001` | Planlanan `test.json` mutfak yakınlık testi arayüzde yok | "Cuisine Proximity" sekmesinde `clean_test.json` seçicisi eklendi ve `test_e2e.py` ile doğrulandı | Muhammad Hamza İqbal | `CLOSED` |
| `BUG-002` | Graph Score okunamayacak kadar küçük; ilk 5 tarifte aynı görünüyor (`0.000009`) | `app.py` içinde bilimsel gösterim (`:.8e`) ile düzeltildi | Muhammad Hamza İqbal | `CLOSED` |
| `BUG-003` | Bilinmeyen malzeme uyarısı iki kez gösteriliyor | `show_warnings()` Türkçe (`grafta bulunmayan`) ve İngilizce uyarıları tekilleştirecek şekilde düzeltildi (`len(app.warning) == 1`) | Muhammad Hamza İqbal | `CLOSED` |
| `BUG-004` | Aynı malzemenin iki yazımı birleşmemiş: `mayonaise` (781) / `mayonnaise` (141) | `src/preprocess.py` `_SYNONYM_MAP`'e `"mayonaise": "mayonnaise"` eklendi; tüm boru hattı yeniden çalıştırıldı (`mayonaise = 0`) | Abdurrahman Güzel | `CLOSED` |
| `BUG-005` | Mutfak doğruluğu ve holdout skorları uygulamadaki motoru değil, ayrı temel yöntemleri ölçüyor | `src/eval.py` %85/%15 sızıntısız gerçek IDF-PPR holdout (`R@10=0.411`), `projection_pmi.pkl` Adamic-Adar (`ROC-AUC=0.955`) ve 3-sinyalli mutfak tahminine (`Acc=0.615`, `F1=0.509`) geçirildi | Abdurrahman Güzel | `CLOSED` |
| `BUG-006` | Bağlam verilmeyince `butter` yerine ilk sırada `black pepper` öneriliyor | `src/engine.py` içinde mutfak-içi karşı-olgusal ikiz tarif eşleşmesi (Within-Cuisine Bipartite Counterfactual Twin Matching) + boyut-düzeltmeli net değişim + makro mutfak profili uyumu eklendi; bağlamsız `butter` → `#1 vegetable oil`, `#2 olive oil` (`black pepper` ve `all-purpose flour` tamamen elendi); `test_faz2_harun.py` ve `test_e2e.py` ile doğrulandı | Harun Avcı | `CLOSED` |
| `BUG-007` | Repoya kazara `.agents/` ve `.claude/` kırık yerel symlink'leri girmiş + `agent_tools.py` float `top_k=3.0` hatası + `use_container_width` deprecation + `st.chat_input` `st.tabs` içinde | Symlink'ler kaldırıldı ve `.gitignore`'a eklendi; `dispatch_tool_call` float `top_k` int'e çeviriyor; `width="stretch"` ve `st.form` ile düzeltildi | Muhammad Hamza İqbal | `CLOSED` |

---

## 3. Otomatik Test Özeti (`pytest`)

- Faz 1 Kontrat Testleri (`tests/test_contracts.py`): `14/14 PASS`
- Faz 2 Graf & 4 Motor Fonksiyonu Testleri (`tests/test_faz2_harun.py`): `8/8 PASS`
- Uçtan Uca Arayüz & Regresyon Testleri (`tests/test_e2e.py`): `8/8 PASS`
- **Toplam:** `30/30 PASS` (`python -B -m pytest -v`)
