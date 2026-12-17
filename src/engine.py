from __future__ import annotations

"""Deterministik Graf Sorgu ve Öneri Motoru (4 Çekirdek Fonksiyon).

Sahipler:
- Harun Avcı: recommend_recipes(), find_contextual_substitutes() (~90-110 satır hedef)
- İbrahim Gündoğmuş: predict_recipe_profile(), build_recipe_blueprint()
Girdi: artifacts/ altındaki graf, küme ve embedding çıktıları
Çıktı: src.contracts içinde tanımlı deterministik yanıt zarfı sözlükleri
"""

from src.contracts import (
    ContextualSubstitutesResponse,
    RecipeBlueprintResponse,
    RecipeProfileResponse,
    RecommendRecipesResponse,
)


# ==============================================================================
# 1. Bölüm: Öneri ve İkame Matematiği (Sahip: Harun Avcı)
# ==============================================================================


def recommend_recipes(
    ingredients: list[str],
    top_k: int = 10,
) -> RecommendRecipesResponse:
    """Ana malzemeleri öne çıkaran IDF-ağırlıklı Personalized PageRank (PPR)
    tabanlı tarif önerisi döndürür.
    """
    raise NotImplementedError("Harun Avcı tarafından Faz 2'de implemente edilecek.")


def find_contextual_substitutes(
    target_ingredient: str,
    context_ingredients: list[str],
    top_k: int = 5,
) -> ContextualSubstitutesResponse:
    """Birlikte kullanım cezalı + bağlam PMI'lı bağlam duyarlı malzeme ikamesi bulur
    (ör. butter - all-purpose flour karışıklığını önleyecek şekilde).
    """
    raise NotImplementedError("Harun Avcı tarafından Faz 2'de implemente edilecek.")


# ==============================================================================
# 2. Bölüm: Mutfak Profili Tahmini ve Tarif İskeleti (Sahip: İbrahim Gündoğmuş)
# ==============================================================================


def predict_recipe_profile(ingredients: list[str]) -> RecipeProfileResponse:
    """test.json tarifleri ve canlı girdiler için 3 sinyalli
    (PPR + Louvain + Node2Vec) mutfak yakınlık profilini tahmin eder.
    """
    raise NotImplementedError("İbrahim Gündoğmuş tarafından Faz 2'de implemente edilecek.")


def build_recipe_blueprint(
    ingredients: list[str],
    target_cuisine: str | None = None,
) -> RecipeBlueprintResponse:
    """Verilen çekirdek malzemeler ve isteğe bağlı hedef mutfak için
    sıfırdan tarif iskeleti (eksik tamamlayıcılar + graf skorları) oluşturur.
    """
    raise NotImplementedError("İbrahim Gündoğmuş tarafından Faz 2'de implemente edilecek.")
