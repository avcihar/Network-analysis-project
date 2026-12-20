# Uçtan Uca Kalite Kontrol ve Test Raporu (Şablon)

**Sorumlu:** Beyzanur Tiril (Faz 4 — Uçtan Uca QA & Kenar Durum Testleri)  
**Test Tarihi:** `YYYY-AA-GG`  
**Test Edilen Sürüm / Commit:** `<commit-hash>`

---

## 1. Arayüz Akışı Test Matrisi

| # | Senaryo / Sekme | Girdi | Beklenen Davranış | Gözlenen Sonuç | Durum (`PASS`/`FAIL`) | İlgili Modül Sahibi |
|---|---|---|---|---|---|---|
| 1 | Tarif Önerisi (Standart) | `["garlic", "tomato", "olive oil"]` | IDF-PPR skoruna göre anlamlı tarifler döner | _Backend birim/entegrasyon geçti (`tests/test_faz2_harun.py`); Streamlit UI bekleniyor_ | `PENDING` | Harun Avcı |
| 2 | Bağlam Duyarlı İkame (Kritik Kenar Durum) | Hedef: `butter`, Bağlam: `["chicken", "tomato paste", "tomato"]` | `all-purpose flour` gibi yüksek birlikte kullanım hatasına düşmeden uygun yağ ikameleri önerilir | _Backend testinde `#1 olive oil`, `all-purpose flour` elendi (`tests/test_faz2_harun.py`); Streamlit UI bekleniyor_ | `PENDING` | Harun Avcı |
| 3 | Eksik / Geçersiz Malzeme Girişi | `["", "bilinmeyen_urun_123"]` | Uygulama çökmez, kullanıcıya anlaşılır uyarı gösterir | _Bekleniyor_ | `PENDING` | Muhammad Hamza İqbal |
| 4 | `test.json` Mutfak Yakınlık Testi | Örnek `clean_test.json` tarifi | 3 sinyalli (PPR + Louvain + Node2Vec) mutfak profili ve yakınlık skorları gösterilir | _Backend testleri geçti (`tests/test_faz2_harun.py`); Streamlit UI bekleniyor_ | `PENDING` | İbrahim Gündoğmuş |
| 5 | AI Şef Sohbeti (Function Calling) | Doğal dilde tarif / ikame sorusu | Gemini yalnızca `engine.py` araç çıktılarındaki graf skorlarına dayanarak yanıt üretir | _Bekleniyor_ | `PENDING` | Muhammad Hamza İqbal |
| 6 | Ağ Özeti & Topluluklar Sekmesi | Sekme açılışı | `node_metrics.csv`, `louvain_clusters.json`, `eval_report.json` ve görseller yüklenir | _Bekleniyor_ | `PENDING` | Beyzanur Tiril |

---

## 2. Bulunan Hatalar ve Çözüm Takibi

| Hata ID | Açıklama | Tekrar Üretme Adımları | Atanan Üye | Durum |
|---|---|---|---|---|
| `BUG-001` | _Örnek kayıt_ | _Adımlar_ | _Üye adı_ | `OPEN` |

---

## 3. Otomatik Test Özeti (`unittest` / `pytest`)

- Faz 1 Kontrat Testleri (`tests/test_contracts.py`): `14/14 PASS`
- Faz 2 Graf & 4 Motor Fonksiyonu Testleri (`tests/test_faz2_harun.py`): `8/8 PASS`
- Faz 4 Uçtan Uca Testler (`pytest -v` / `tests/test_e2e.py`): _Faz 4 tamamlandığında güncellenecek._
