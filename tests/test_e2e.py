from __future__ import annotations

"""Uçtan Uca Arayüz ve Kenar Durum Testleri.

Sahip: Beyzanur Tiril (Faz 4 — Kalite Kontrol & Kenar Durum Testleri)
Çapraz İnceleme: Abdurrahman Güzel

Testler Streamlit'in AppTest aracıyla app.py'yi tarayıcı açmadan çalıştırır:
kutulara yazar, butonlara basar ve ekranda çıkan sonucu kontrol eder.
"""

import json

import pytest
from streamlit.testing.v1 import AppTest

from src.config import (
    BIPARTITE_GRAPH_PATH,
    CLEAN_TEST_PATH,
    LOUVAIN_CLUSTERS_PATH,
    NODE2VEC_KV_PATH,
    PROJECT_ROOT,
    PROJECTION_PMI_PATH,
    RECIPE_SETS_PATH,
)
from src.agent_tools import dispatch_tool_call
from src.contracts import CUISINE_SET
from src.engine import build_recipe_blueprint

REQUIRED_FILES = (BIPARTITE_GRAPH_PATH, PROJECTION_PMI_PATH, RECIPE_SETS_PATH, NODE2VEC_KV_PATH)

needs_models = pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED_FILES),
    reason="Önce çalıştır: python -m src.build_graphs ve python -m src.train_and_eval",
)


def _open_app() -> AppTest:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    _assert_no_crash(app)
    return app


def _assert_no_crash(app: AppTest) -> None:
    """Ne yakalanmamış istisna ne de kırmızı hata kutusu olmalı."""
    assert not app.exception
    assert not app.error


def _submit(app: AppTest, button: str, **inputs: str) -> AppTest:
    """Etiketine göre kutuları doldurur, butona basar ve uygulamanın çökmediğini doğrular."""
    for label, value in inputs.items():
        box = next(item for item in app.text_input if item.label == label.replace("_", " "))
        box.set_value(value)
    next(item for item in app.button if item.label == button).click()
    app.run()
    _assert_no_crash(app)
    return app


@needs_models
@pytest.mark.parametrize("text", ["", " , ,", ", bilinmeyen_urun_123"])
def test_invalid_and_empty_ingredient_input(text: str) -> None:
    """Eksik veya geçersiz malzeme girişlerinde sistemin çökmeden anlamlı yanıt
    döndürdüğünü doğrular.
    """
    app = _submit(_open_app(), "Find Recipes", Available_ingredients=text)
    assert app.warning
    assert not any("Recipe #" in item.value for item in app.subheader)

    app = _submit(_open_app(), "Find Substitutes", Ingredient_to_replace=text)
    assert app.warning

    app = _submit(_open_app(), "Predict Cuisine", Recipe_ingredients=text)
    assert app.warning
    assert not app.success


@needs_models
def test_butter_substitute_avoids_flour_in_tomato_chicken_context() -> None:
    """tavuk + salça + domates bağlamında tereyağı ikamesinin all-purpose flour
    hatasına düşmediğini doğrular.
    """
    app = _submit(
        _open_app(),
        "Find Substitutes",
        Ingredient_to_replace="butter",
        Other_ingredients_in_your_recipe="chicken, tomato paste, tomato",
    )
    # Analitik sekmesinin de tabloları var; ikame tablosunu sütunundan buluyoruz.
    table = next(item.value for item in app.dataframe if "context_pmi" in item.value.columns)
    names = table["ingredient"].tolist()
    assert names[0] == "olive oil"
    assert "all-purpose flour" not in names


@needs_models
def test_context_free_butter_substitute_bug_006() -> None:
    """BUG-006 regresyon: bağlam verilmediğinde tereyağı ikamesi black pepper
    veya all-purpose flour yerine gerçek yağ ikamelerini öne çıkarmalıdır.
    """
    app = _submit(
        _open_app(),
        "Find Substitutes",
        Ingredient_to_replace="butter",
        Other_ingredients_in_your_recipe="",
    )
    table = next(item.value for item in app.dataframe if "context_pmi" in item.value.columns)
    names = table["ingredient"].tolist()
    assert names[0] in {"vegetable oil", "olive oil"}
    assert "black pepper" not in names
    assert "all-purpose flour" not in names


@needs_models
def test_end_to_end_recommendation_and_profile_flow() -> None:
    """Öneri, profil tahmini ve tarif iskeleti akışlarının kontrat şemasına uygun
    uçtan uca çalıştığını doğrular.
    """
    recipe = json.loads(CLEAN_TEST_PATH.read_text(encoding="utf-8"))[0]
    text = ", ".join(recipe["ingredients"])

    app = _submit(_open_app(), "Find Recipes", Available_ingredients=text)
    assert sum("Recipe #" in item.value for item in app.subheader) == 5

    app = _submit(_open_app(), "Predict Cuisine", Recipe_ingredients=text)
    assert app.success[0].value.startswith("Predicted cuisine:")

    # Tarif iskeletinin ayrı bir ekranı yok (yalnızca AI Şef kullanır); doğrudan çağrılır.
    blueprint = build_recipe_blueprint(recipe["ingredients"])
    assert blueprint["target_cuisine"] in CUISINE_SET
    assert blueprint["suggested_additions"]


def test_analytics_tab_shows_network_summary() -> None:
    """Ağ Özeti & Topluluklar sekmesinin ağ metriklerini ve toplulukları gösterdiğini doğrular."""
    clusters = json.loads(LOUVAIN_CLUSTERS_PATH.read_text(encoding="utf-8"))
    gm = clusters["global_metrics"]

    app = _open_app()
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Ingredients"] == f"{gm['num_nodes']:,}"
    assert metrics["Communities"] == str(gm["num_communities"])

    first_cid = next(iter(clusters["community_top_ingredients"]))
    app.selectbox(key="analytics_community").select(first_cid).run()
    _assert_no_crash(app)


@needs_models
def test_no_duplicate_warning_and_test_dataset_selector_and_ai_chef_form() -> None:
    """BUG-001, BUG-003, AI Şef form sekmesi ve agent_tools float top_k düzeltmelerini doğrular."""
    # BUG-003: Bilinmeyen malzeme uyarısı tek kutu olmalı (çift uyarı yok)
    app = _submit(_open_app(), "Find Recipes", Available_ingredients="garlic, bilinmeyen_urun_123")
    assert len(app.warning) == 1

    # BUG-001: test.json veri seti seçicisi ile mutfak tahmini
    app2 = _open_app()
    app2.radio(key="cuisine_input_mode").set_value("Select recipe from test dataset").run()
    _assert_no_crash(app2)
    next(item for item in app2.button if item.label == "Predict Cuisine").click()
    app2.run()
    _assert_no_crash(app2)
    assert app2.success and app2.success[0].value.startswith("Predicted cuisine:")

    # AI Şef sekmesi form ile (st.tabs dışına sızmadan) çalışmalı
    app3 = _open_app()
    app3.text_input(key="ai_chef_prompt").set_value("Suggest a recipe with garlic and tomato")
    next(item for item in app3.button if item.label == "Send").click()
    app3.run()
    _assert_no_crash(app3)
    assert len(app3.chat_message) >= 2

    # agent_tools: Gemini Protobuf float top_k (3.0) hatasız int'e çevrilmeli
    res = dispatch_tool_call("recommend_recipes", {"ingredients": ["garlic", "tomato"], "top_k": 3.0})
    assert "error" not in res
    assert len(res["recommendations"]) == 3


@needs_models
def test_full_graph_explorer_payload_and_html() -> None:
    """Tam ölçekli etkileşimli çizge gezgininin tüm 2.675 düğüm ve 56.941 kenarı ürettiğini doğrular."""
    from src.ui.full_graph_explorer import build_full_graph_html, prepare_full_graph_payload

    payload = prepare_full_graph_payload()
    assert payload["stats"]["proj_nodes"] == 2675
    assert payload["stats"]["proj_edges"] == 56941
    assert payload["stats"]["bi_nodes"] == 44512
    assert payload["stats"]["bi_edges"] == 423514
    assert len(payload["nodes"]) == 2675
    assert len(payload["edges"]) == 56941 * 3
    assert len(payload["cuisines"]) == 20
    html_doc = build_full_graph_html(payload)
    assert "<canvas id=\"canvas\"></canvas>" in html_doc
    assert "Otomatik Tur" in html_doc
