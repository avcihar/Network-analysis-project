# Uçtan Uca Kalite Kontrol ve Test Raporu

**Sorumlu:** Beyzanur Tiril (Faz 4 — Uçtan Uca QA & Kenar Durum Testleri)  
**Test Tarihi:** `2026-12-23`  
**Test Edilen Sürüm / Commit:** `bbc8e96`

---

## 1. Arayüz Akışı Test Matrisi

| # | Senaryo / Sekme | Girdi | Beklenen Davranış | Gözlenen Sonuç | Durum (`PASS`/`FAIL`) | İlgili Modül Sahibi |
|---|---|---|---|---|---|---|
| 1 | Tarif Önerisi (Standart) | `["garlic", "tomato", "olive oil"]` | IDF-PPR skoruna göre anlamlı tarifler döner | `#15620`, `#25172`, `#22899` (italian) döndü; hata yok | `PASS` | Harun Avcı |
| 2 | Bağlam Duyarlı İkame (Kritik Kenar Durum) | Hedef: `butter`, Bağlam: `["chicken", "tomato paste", "tomato"]` | `all-purpose flour` gibi yüksek birlikte kullanım hatasına düşmeden uygun yağ ikameleri önerilir | `#1 olive oil`, `#2 basil`, `#3 oregano`; `all-purpose flour` listede yok | `PASS` | Harun Avcı |
| 3 | Eksik / Geçersiz Malzeme Girişi | `["", "bilinmeyen_urun_123"]` | Uygulama çökmez, kullanıcıya anlaşılır uyarı gösterir | Uygulama çökmedi; bilinmeyen malzeme uyarısı gösterildi, tarif listelenmedi | `PASS` | Muhammad Hamza İqbal |
| 4 | `test.json` Mutfak Yakınlık Testi | Örnek `clean_test.json` tarifi | 3 sinyalli (PPR + Louvain + Node2Vec) mutfak profili ve yakınlık skorları gösterilir | Elle girilen malzemelerle 3 sinyalli tahmin çalışıyor; ancak arayüzde `clean_test.json` tarifi seçme özelliği yok (`BUG-001`) | `FAIL` | İbrahim Gündoğmuş |
| 5 | AI Şef Sohbeti (Function Calling) | Doğal dilde tarif / ikame sorusu | Gemini yalnızca `engine.py` araç çıktılarındaki graf skorlarına dayanarak yanıt üretir | Henüz test edilmedi (`GEMINI_API_KEY` gerekli). Anahtar yokken çökmeden "Gemini API key is missing." mesajı veriyor | `PENDING` | Muhammad Hamza İqbal |
| 6 | Ağ Özeti & Topluluklar Sekmesi | Sekme açılışı | `node_metrics.csv`, `louvain_clusters.json`, `eval_report.json` ve görseller yüklenir | Metrikler, 6 topluluk, değerlendirme skorları ve Python grafikleri yüklendi; Gephi haritaları yüklendi | `PASS` | Beyzanur Tiril |

---

## 2. Bulunan Hatalar ve Çözüm Takibi

| Hata ID | Açıklama | Tekrar Üretme Adımları | Atanan Üye | Durum |
|---|---|---|---|---|
| `BUG-001` | Planlanan `test.json` mutfak yakınlık testi arayüzde yok | "Cuisine Proximity" sekmesini aç; yalnızca elle malzeme girilebiliyor | Muhammad Hamza İqbal | `OPEN` |
| `BUG-002` | Graph Score okunamayacak kadar küçük; ilk 5 tarifte aynı görünüyor (`0.000009`) | `garlic, tomato, olive oil` ile "Find Recipes" | Muhammad Hamza İqbal | `OPEN` |
| `BUG-003` | Bilinmeyen malzeme uyarısı iki kez gösteriliyor | `bilinmeyen_urun_123` ile "Find Recipes" | Muhammad Hamza İqbal | `OPEN` |
| `BUG-004` | Aynı malzemenin iki yazımı birleşmemiş: `mayonaise` (781) / `mayonnaise` (141) | `clean_train.json` içindeki malzemeleri say | Abdurrahman Güzel | `OPEN` |
| `BUG-005` | Mutfak doğruluğu ve holdout skorları uygulamadaki motoru değil, ayrı temel yöntemleri (Naive Bayes, birlikte kullanım) ölçüyor | `src/eval.py` dosyasını incele | Abdurrahman Güzel | `OPEN` |
| `BUG-006` | Bağlam verilmeyince `butter` yerine ilk sırada `black pepper` öneriliyor | "Ingredient to replace": `butter`, diğer kutu boş | Harun Avcı | `OPEN` |

---

## 3. Otomatik Test Özeti (`unittest` / `pytest`)

- Faz 1 Kontrat Testleri (`tests/test_contracts.py`): `14/14 PASS`
- Faz 2 Graf & 4 Motor Fonksiyonu Testleri (`tests/test_faz2_harun.py`): `8/8 PASS`
- Faz 4 Uçtan Uca Testler (`pytest -v` / `tests/test_e2e.py`): `6/6 PASS`