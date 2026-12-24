from __future__ import annotations

"""Veri / NLP Ön İşleme Hattı.

Sahip: Abdurrahman Güzel
Çapraz İnceleme: Beyzanur Tiril
Kontrat Şeması: artifacts/SCHEMA.md (v1.0.0) & src/contracts.py
Girdi: data/raw/train.json, data/raw/test.json
Çıktı: artifacts/clean_train.json, artifacts/clean_test.json
"""

import json
import re
import unicodedata
from pathlib import Path

from src.config import CLEAN_TEST_PATH, CLEAN_TRAIN_PATH, RAW_TEST_PATH, RAW_TRAIN_PATH
from src.contracts import (
    TestRecipe,
    TrainRecipe,
    validate_clean_test,
    validate_clean_train,
)

# İsteğe bağlı NLTK WordNetLemmatizer desteği (veri yoksa kural tabanlı fallback)
try:
    from nltk.stem import WordNetLemmatizer as _WordNetLemmatizer

    _WNL = _WordNetLemmatizer()
    _WNL.lemmatize("tomatoes")
except Exception:
    _WNL = None

# Bilinen marka/üretici kalıpları (uzundan kısaya uygulanır)
_BRAND_PATTERNS: tuple[str, ...] = (
    "i can't believe it's not butter",
    "bob's red mill",
    "hidden valley",
    "country crock",
    "old el paso",
    "newman's own",
    "tony chachere's",
    "frank's redhot",
    "betty crocker",
    "duncan hines",
    "land o lakes",
    "clabber girl",
    "arm & hammer",
    "diamond crystal",
    "lea & perrins",
    "hellmann's",
    "best foods",
    "miracle whip",
    "grey poupon",
    "cool whip",
    "wish-bone",
    "red gold",
    "san marzano",
    "king arthur",
    "gold medal",
    "uncle ben's",
    "del monte",
    "philadelphia",
    "pillsbury",
    "sargento",
    "bertolli",
    "kikkoman",
    "mccormick",
    "campbell's",
    "campbells",
    "progresso",
    "swanson",
    "johnsonville",
    "oscar mayer",
    "velveeta",
    "bisquick",
    "ghirardelli",
    "fleischmann's",
    "nabisco",
    "tostitos",
    "barilla",
    "french's",
    "lawry's",
    "zatarain's",
    "smucker's",
    "knorr",
    "heinz",
    "kraft",
    "bacardi",
    "oreo",
    "maggi",
    "ortega",
    "herdez",
    "rotel",
    "goya",
    "jiffy",
    "crisco",
    "mazola",
    "wesson",
    "karo",
    "argo",
    "dole",
    "lipton",
    "morton",
    "maldon",
    "hunt's",
    "bush's",
    "pam",
    "ritz",
    "tabasco",
    "colman's",
)

# Temizlenecek birim, hazırlama, boyut ve yağ/tuz sıfatları
_STOP_WORDS: frozenset[str] = frozenset(
    {
        # Birimler ve miktarlar
        "oz", "ounce", "ounces", "lb", "lbs", "pound", "pounds", "kg", "g", "mg",
        "cup", "cups", "tbsp", "tbs", "tsp", "tablespoon", "tablespoons",
        "teaspoon", "teaspoons", "pkg", "package", "packages", "can", "cans",
        "canned", "jar", "jars", "jarred", "bottle", "bottles", "bottled",
        "bag", "bags", "box", "boxes", "slice", "slices",
        "sprig", "sprigs", "stalk", "stalks", "head", "heads", "bunch", "bunches",
        "pinch", "dash", "strip", "strips", "piece", "pieces", "inch", "inches",
        "quart", "quarts", "pint", "pints", "liter", "liters", "gallon", "stick",
        "sticks", "envelope", "envelopes", "packet", "packets", "container",
        "fillet", "fillets", "halve", "halves", "cube", "cubes", "block", "blocks",
        "wedge", "wedges", "sheet", "sheets", "roll", "rolls", "link", "links",
        "ear", "ears", "knob", "drop", "drops", "handful", "section", "sections",
        # Hazırlama / doku / pişirme durumları
        "fresh", "freshly", "dried", "dry", "frozen", "thawed", "chopped", "chop",
        "finely", "fine", "coarsely", "coarse", "roughly", "lightly", "thinly",
        "thickly", "diced", "dice", "sliced", "minced", "mince", "crushed", "crush",
        "grated", "shredded", "julienned", "peeled", "peel", "seeded", "deveined",
        "devein", "pitted", "stemmed", "trimmed", "rinsed", "rins", "rinse",
        "drained", "drain", "undrained", "undrain", "squeezed", "cooked", "cook",
        "uncooked", "uncook", "raw", "boiled", "steamed", "roasted", "roast",
        "toasted", "toast", "grilled", "baked", "fried", "sauteed", "broiled",
        "braised", "smoked", "blanched", "poached", "charred", "softened", "soften",
        "melted", "beaten", "whisked", "whipped", "whip", "packed", "pack",
        "firmly", "sifted", "divided", "halved", "quartered", "mashed", "crumbled",
        "flaked", "cubed", "torn", "bruised", "scrubbed", "scrub", "snipped",
        "split", "cut", "into", "well", "and", "or", "with", "without", "for",
        "plus", "more", "about", "as", "needed", "taste", "optional", "to", "in",
        "style", "flavor", "flavored", "unflavored", "seasoned", "unseasoned",
        "prepared", "instant", "quick", "fast", "condensed", "evaporated",
        "unbleached", "bleached", "enriched", "virgin", "extra", "classic",
        "classico", "original", "traditional", "homestyle", "homemade", "organic",
        "natural", "pure", "real", "regular", "standard", "quality", "premium",
        "select", "choice", "grade", "best", "refrigerated", "self-rising",
        "unpacked", "loose", "loosely", "unsifted", "skinned", "bone-in",
        "boneless", "skinless", "skin-on", "trimmed", "untrimmed", "cored",
        "hulled", "shelled", "unshelled", "cleaned", "washed", "unpeeled",
        "zested", "juiced", "cracked", "coarse-ground", "fresh-ground",
        "store-bought", "ready", "use", "heated", "cooled", "chilled", "warm",
        "warmed", "cold", "room", "temperature", "hot", "boiling", "lukewarm",
        "reduced-fat", "low-fat", "fat-free", "non-fat", "low-sodium",
        "reduced-sodium", "less-sodium", "low-salt", "salt-free", "no-salt",
        "sharp", "creamy", "crumble", "crumbles", "crumbled", "lump",
        "active", "fast-rising", "rapid-rise", "thread", "threads", "dark",
        # Boyut / yağ / tuz / şeker nitelikleri
        "large", "medium", "small", "jumbo", "mini", "miniature", "big", "tiny",
        "thin", "thick", "wide", "narrow", "short", "long", "tall", "flat",
        "lean", "fat", "low", "less", "lower", "reduced", "free", "no", "nonfat",
        "non", "skim", "skimmed", "part", "part-skim", "sodium", "unsalted",
        "salted", "unsweetened", "sweetened", "lightly-salted", "light", "lite",
        "heavy", "mild", "ripe", "unripe", "overripe", "young", "baby", "tender",
        "crisp", "crispy", "crunchy", "firm", "soft", "smooth", "chunky", "plain",
        "whole", "all", "purpose", "purposeful", "percent", "pct",
        "color", "colored", "new", "old", "super", "ultra", "double", "triple",
        "single", "very", "just", "only", "plus", "added", "skinnless",
        "stewed", "fire-roasted", "sun-dried", "oven-roasted", "slow-cooked",
        "quick-cooking", "long-grain", "short-grain", "medium-grain", "grain",
        "kernel", "kernels", "breast", "breasts", "thigh", "thighs", "wing",
        "wings", "drumstick", "drumsticks", "loin", "tenderloin", "chop", "chops",
        "steak", "steaks", "rib", "ribs", "fillet", "shoulder", "rump", "round",
        "brisket", "flank", "sirloin", "filet", "filets",
    }
)

# Sadece baharatların önünde anlamı olmayan "ground" kelimesi kaldırılır
_KEEP_GROUND_WITH: frozenset[str] = frozenset(
    {"beef", "pork", "turkey", "chicken", "lamb", "veal", "meat", "sausage", "bison", "duck"}
)

# Lemmatizasyonda son "-s" eki korunacak kelimeler
_PLURAL_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "asparagus", "bass", "cactus", "citrus", "couscous", "cress", "grits",
        "hummus", "lemongrass", "molasses", "mousse", "nachos", "oats", "okra",
        "parsley", "peas", "pesto", "prosciutto", "quinoa", "ricotta", "salsa",
        "swiss", "tapas", "tapioca", "watercress", "worcestershire", "brie",
        "feta", "ghee", "chili", "chilli", "kimchi", "miso", "nori", "sake",
        "tahini", "tofu", "udon", "wasabi", "yuzu", "mascarpone", "parmesan",
        "romano", "asiago", "cheddar", "mozzarella", "provolone", "gouda",
        "gruyere", "havarti", "fontina", "pecorino", "manchego", "halloumi",
        "paneer", "tamarind", "cardamom", "cinnamon", "cumin", "turmeric",
        "saffron", "sumac", "zaatar", "garam", "masala", "chorizo", "marsala",
        "mirin", "dashi", "hoisin", "sriracha", "harissa", "adobo", "gochujang",
        "bulgur", "farro", "spelt", "millet", "barley", "rye", "corn", "rice",
    }
)

# Kanonik malzeme eşanlamlı ve yazım hatası sözlüğü
_SYNONYM_MAP: dict[str, str] = {
    "all purpose flour": "all-purpose flour",
    "purpose flour": "all-purpose flour",
    "plain flour": "all-purpose flour",
    "white flour": "all-purpose flour",
    "flour": "all-purpose flour",
    "tumeric": "turmeric",
    "yoghurt": "yogurt",
    "mayonaise": "mayonnaise",
    "catsup": "ketchup",
    "bicarbonate soda": "baking soda",
    "sodium bicarbonate": "baking soda",
    "corn starch": "cornstarch",
    "maize starch": "cornstarch",
    "confectioner sugar": "powdered sugar",
    "confectioners sugar": "powdered sugar",
    "icing sugar": "powdered sugar",
    "caster sugar": "sugar",
    "castor sugar": "sugar",
    "granulated sugar": "sugar",
    "white sugar": "sugar",
    "cane sugar": "sugar",
    "superfine sugar": "sugar",
    "scallion": "green onion",
    "spring onion": "green onion",
    "salad onion": "green onion",
    "purple onion": "red onion",
    "yellow onion": "onion",
    "white onion": "onion",
    "sweet onion": "onion",
    "vidalia onion": "onion",
    "spanish onion": "onion",
    "roma tomato": "tomato",
    "plum tomato": "tomato",
    "vine tomato": "tomato",
    "cherry tomato": "tomato",
    "grape tomato": "tomato",
    "beefsteak tomato": "tomato",
    "heirloom tomato": "tomato",
    "tomato puree": "tomato paste",
    "garbanzo bean": "chickpea",
    "garbanzo": "chickpea",
    "coriander leaf": "cilantro",
    "cilantro leaf": "cilantro",
    "chinese parsley": "cilantro",
    "aubergine": "eggplant",
    "courgette": "zucchini",
    "capsicum": "bell pepper",
    "prawn": "shrimp",
    "rocket": "arugula",
    "swede": "rutabaga",
    "broad bean": "fava bean",
    "haricot vert": "green bean",
    "string bean": "green bean",
    "snap bean": "green bean",
    "french bean": "green bean",
    "kosher salt": "salt",
    "sea salt": "salt",
    "table salt": "salt",
    "iodized salt": "salt",
    "flaky salt": "salt",
    "black peppercorn": "black pepper",
    "peppercorn": "black pepper",
    "chile": "chili pepper",
    "chilli": "chili pepper",
    "chili": "chili pepper",
    "jalapeno chile": "jalapeno",
    "jalapeno chili": "jalapeno",
    "jalapeno pepper": "jalapeno",
    "jalapeno": "jalapeno",
    "serrano chile": "serrano pepper",
    "serrano chili": "serrano pepper",
    "habanero chile": "habanero pepper",
    "habanero chili": "habanero pepper",
    "poblano chile": "poblano pepper",
    "poblano chili": "poblano pepper",
    "ancho chile": "ancho chili pepper",
    "ancho chile pepper": "ancho chili pepper",
    "thai chile": "thai chili pepper",
    "thai chili": "thai chili pepper",
    "bird eye chile": "thai chili pepper",
    "chili flake": "red pepper flake",
    "chile flake": "red pepper flake",
    "red chile pepper": "red chili pepper",
    "red chile": "red chili pepper",
    "green chile": "green chili pepper",
    "chile pepper": "chili pepper",
    "red pepper": "red bell pepper",
    "green pepper": "green bell pepper",
    "yellow pepper": "yellow bell pepper",
    "orange pepper": "orange bell pepper",
    "roasted red pepper": "red bell pepper",
    "whipping cream": "heavy cream",
    "double cream": "heavy cream",
    "single cream": "light cream",
    "half half": "half and half",
    "creme fraiche": "sour cream",
    "parmigiano reggiano": "parmesan cheese",
    "parmigiano reggiano cheese": "parmesan cheese",
    "parmigiano": "parmesan cheese",
    "parmesan": "parmesan cheese",
    "pecorino romano cheese": "pecorino cheese",
    "monterey jack": "monterey jack cheese",
    "cheddar": "cheddar cheese",
    "mozzarella": "mozzarella cheese",
    "feta": "feta cheese",
    "ricotta": "ricotta cheese",
    "provolone": "provolone cheese",
    "gruyere": "gruyere cheese",
    "pecorino romano": "pecorino cheese",
    "goat cheese": "chevre",
    "greek yogurt": "yogurt",
    "soya sauce": "soy sauce",
    "shoyu": "soy sauce",
    "tamari": "soy sauce",
    "asian fish sauce": "fish sauce",
    "thai fish sauce": "fish sauce",
    "nuoc mam": "fish sauce",
    "nam pla": "fish sauce",
    "thai red curry paste": "red curry paste",
    "thai green curry paste": "green curry paste",
    "cider vinegar": "apple cider vinegar",
    "taco seasoning mix": "taco seasoning",
    "italian seasoning mix": "italian seasoning",
    "vegetable oil cooking spray": "cooking spray",
    "pinenut": "pine nut",
    "salt black pepper": "black pepper",
    "black eyed peas": "black-eyed pea",
    "ketchup": "ketchup",
    "worcestershire": "worcestershire sauce",
    "evoo": "olive oil",
    "salad oil": "vegetable oil",
    "canola": "canola oil",
    "rapeseed oil": "canola oil",
    "ghee": "clarified butter",
    "margarine": "butter",
    "shortening": "vegetable shortening",
    "lard": "pork lard",
    "chicken stock": "chicken broth",
    "beef stock": "beef broth",
    "vegetable stock": "vegetable broth",
    "veggie broth": "vegetable broth",
    "pork stock": "pork broth",
    "fish stock": "fish broth",
    "parsley leaf": "parsley",
    "italian parsley": "parsley",
    "flat leaf parsley": "parsley",
    "curly parsley": "parsley",
    "bay leaf": "bay leaf",
    "basil leaf": "basil",
    "sweet basil": "basil",
    "thai basil": "basil",
    "mint leaf": "mint",
    "thyme leaf": "thyme",
    "oregano leaf": "oregano",
    "rosemary leaf": "rosemary",
    "sage leaf": "sage",
    "tarragon leaf": "tarragon",
    "dill weed": "dill",
    "lemon juice": "lemon juice",
    "lime juice": "lime juice",
    "orange juice": "orange juice",
    "lemon peel": "lemon zest",
    "lime peel": "lime zest",
    "orange peel": "orange zest",
    "baking potato": "potato",
    "russet potato": "potato",
    "yukon gold potato": "potato",
    "red potato": "potato",
    "sweet potato": "sweet potato",
    "yam": "sweet potato",
    "pinto": "pinto bean",
    "kidney": "kidney bean",
    "red kidney bean": "kidney bean",
    "black bean": "black bean",
    "cannellini": "cannellini bean",
    "great northern bean": "white bean",
    "navy bean": "white bean",
    "spaghetti noodle": "spaghetti",
    "pasta": "spaghetti",
    "breadcrumb": "bread crumb",
    "panko breadcrumb": "panko",
    "panko bread crumb": "panko",
    "egg yolk": "egg yolk",
    "egg white": "egg white",
    "buttermilk": "buttermilk",
    "cornmeal": "corn meal",
    "polenta": "corn meal",
    "sticky rice": "glutinous rice",
    "sushi rice": "short-grain rice",
    "jasmine rice": "rice",
    "basmati rice": "rice",
    "white rice": "rice",
    "brown rice": "brown rice",
    "arborio rice": "rice",
    "wild rice": "wild rice",
    "black olive": "olive",
    "green olive": "olive",
    "kalamata olive": "olive",
    "nicoise olive": "olive",
    "almond": "almond",
    "walnut": "walnut",
    "pecan": "pecan",
    "peanut": "peanut",
    "cashew": "cashew",
    "pine nut": "pine nut",
    "pignoli": "pine nut",
    "sesame": "sesame seed",
    "poppy": "poppy seed",
    "garlic powder": "garlic powder",
    "onion powder": "onion powder",
    "ginger root": "ginger",
    "lemongrass": "lemon grass",
    "pepper": "black pepper",
    "cayenne": "cayenne pepper",
    "cayenne chile": "cayenne pepper",
    "paprika": "paprika",
    "five spice": "five-spice powder",
    "chinese five spice": "five-spice powder",
    "chinese five-spice powder": "five-spice powder",
    "five spice powder": "five-spice powder",
    "garlic clove": "garlic",
    "clove garlic": "garlic",
}

_LOW_SALT_RE = re.compile(
    r"\b(?:low|less|lower|reduced|no|free)\s+(?:sodium|salt)(?:\s+added)?\b|\bsalt\s+free\b"
)
_GARLIC_CLOVE_RE = re.compile(r"\bgarlic\s+cloves?\b|\bcloves?\s+(?:of\s+)?garlic\b")
_IRREGULAR_LEMMAS: dict[str, str] = {
    "chilies": "chili",
    "chillies": "chili",
    "chiles": "chile",
    "tomatoes": "tomato",
    "potatoes": "potato",
    "leaves": "leaf",
    "cloves": "clove",
    "olives": "olive",
    "chives": "chive",
    "endives": "endive",
    "berries": "berry",
    "cherries": "cherry",
    "anchovies": "anchovy",
    "capers": "caper",
    "cookies": "cookie",
    "brownies": "brownie",
    "veggies": "veggie",
    "fries": "fries",
    "krispies": "krispies",
}

_PAREN_RE = re.compile(r"\([^)]*\)")
_PCT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*%")
_NUM_RE = re.compile(r"\b\d+(?:[./-]\d+)?\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s-]")
_MULTISPACE_RE = re.compile(r"\s+")
_BRAND_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(b) for b in _BRAND_PATTERNS) + r")\b"
)
_PREP_CLAUSE_WORDS: frozenset[str] = frozenset(
    {
        "drain", "drained", "rinse", "rinsed", "rins", "chop", "chopped", "slice",
        "sliced", "dice", "diced", "mince", "minced", "soften", "softened",
        "thaw", "thawed", "cook", "cooked", "peel", "peeled", "devein",
        "deveined", "crush", "crushed", "scrub", "scrubbed", "toast", "toasted",
        "split", "cut", "squeeze", "squeezed", "undrain", "undrained", "beat",
        "beaten", "melt", "melted", "shred", "shredded", "grate", "grated",
    }
)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _lemmatize_word(word: str) -> str:
    if word in _IRREGULAR_LEMMAS:
        return _IRREGULAR_LEMMAS[word]
    if len(word) <= 3 or word in _PLURAL_EXCEPTIONS or "-" in word:
        return word
    if _WNL is not None:
        lemma = _WNL.lemmatize(word, pos="n")
        if lemma != word and len(lemma) >= 3:
            return lemma
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ves") and len(word) > 4:
        if word in {"cloves", "olives", "chives", "endives"}:
            return word[:-1]
        if word == "leaves":
            return "leaf"
        return word[:-3] + "f"
    if word.endswith(("ches", "shes", "xes", "zes", "sses")) and len(word) > 4:
        return word[:-2]
    if word.endswith("oes") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def clean_ingredient(raw_ingredient: str) -> str:
    """Tek bir malzeme adını küçük harf, birim/sıfat/marka temizliği, lemmatizasyon
    ve eşanlamlı birleştirme uygulayarak kanonik forma indirir.
    """
    if not isinstance(raw_ingredient, str):
        return ""
    # NFKD öncesi marka sembollerini kaldır (aksi halde ™ -> "tm" olur)
    text = raw_ingredient.replace("®", " ").replace("™", " ").replace("℠", " ")
    text = _strip_accents(text).lower().strip()
    if not text:
        return ""

    # Parantez içi ölçüler, yüzdeler, semboller ve markalar
    text = text.replace("&", " and ").replace("’", "'").replace("`", "'")
    text = _PAREN_RE.sub(" ", text)
    text = _PCT_RE.sub(" ", text)
    text = _MULTISPACE_RE.sub(" ", text).strip()
    text = _BRAND_RE.sub(" ", text)
    text = _LOW_SALT_RE.sub(" ", text)
    text = _GARLIC_CLOVE_RE.sub("garlic", text)

    # Virgül sonrası hazırlama cümleciklerini kırp (örn. "corn, drained")
    if "," in text:
        head, tail = text.split(",", 1)
        tail_words = set(re.findall(r"[a-z]+", tail))
        if head.strip() and (tail_words & _PREP_CLAUSE_WORDS):
            # "boneless, skinless chicken breast" durumunu koru
            if re.sub(r"[^a-z]", "", head) not in {"boneless", "skinless", "fresh", "frozen", "dried"}:
                text = head
        text = text.replace(",", " ")

    # Özel kanonik birleşik ifadeleri koru
    text = text.replace("all purpose", "all-purpose")
    text = text.replace("all-purpose", "xallpurposex")
    text = text.replace("half-and-half", "xhalfandhalfx")
    text = text.replace("half and half", "xhalfandhalfx")
    text = text.replace("half half", "xhalfandhalfx")
    text = text.replace("five-spice", "xfivespicex")
    text = text.replace("five spice", "xfivespicex")
    text = text.replace("-", " ")
    text = _NUM_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = text.replace("xallpurposex", "all-purpose")
    text = text.replace("xhalfandhalfx", "half-and-half")
    text = text.replace("xfivespicex", "five-spice")
    text = _MULTISPACE_RE.sub(" ", text).strip()

    raw_tokens = text.split()
    tokens: list[str] = []
    has_meat = any(t in _KEEP_GROUND_WITH for t in raw_tokens)
    for tok in raw_tokens:
        if tok == "ground" and has_meat:
            tokens.append(tok)
            continue
        if tok in _STOP_WORDS or tok == "ground":
            continue
        tokens.append(_lemmatize_word(tok))

    # Ardışık tekrarları kaldır ("olive olive oil" -> "olive oil")
    deduped: list[str] = []
    for tok in tokens:
        if not deduped or deduped[-1] != tok:
            deduped.append(tok)

    # Eğer tüm tokenlar silindiyse ham normalize metni koru (boş malzeme üretme)
    candidate = " ".join(deduped).strip()
    if not candidate:
        fallback = _MULTISPACE_RE.sub(" ", _NON_ALPHA_RE.sub(" ", _strip_accents(raw_ingredient).lower())).strip()
        candidate = fallback or raw_ingredient.strip().lower()

    # Korunan tokenları okunabilir hale getir ve eşanlamlı haritasını uygula
    candidate = candidate.replace("half-and-half", "half and half")
    candidate = _SYNONYM_MAP.get(candidate, candidate)
    # "cheese" gibi genel kelimeler korunur; uçlardaki tire/boşluk temizlenir
    candidate = candidate.strip(" -")
    return candidate or raw_ingredient.strip().lower()


def preprocess_dataset(
    input_path: Path,
    output_path: Path,
) -> list[TrainRecipe] | list[TestRecipe]:
    """Ham JSON veri setini temizler ve belirtilen kontrat yoluna yazar."""
    with input_path.open("r", encoding="utf-8") as fh:
        raw_data = json.load(fh)

    cleaned: list[dict] = []
    has_cuisine = False
    for row in raw_data:
        seen: set[str] = set()
        clean_ings: list[str] = []
        for raw_ing in row.get("ingredients", []):
            norm = clean_ingredient(raw_ing)
            if norm and norm not in seen:
                seen.add(norm)
                clean_ings.append(norm)
        record: dict = {"id": int(row["id"])}
        if "cuisine" in row:
            has_cuisine = True
            record["cuisine"] = str(row["cuisine"])
        record["ingredients"] = clean_ings
        cleaned.append(record)

    errors = validate_clean_train(cleaned) if has_cuisine else validate_clean_test(cleaned)
    if errors:
        raise ValueError(
            f"Temizlenen veri kontrat doğrulamasından geçemedi ({output_path.name}): {errors[:5]}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(cleaned, fh, ensure_ascii=False)
    return cleaned  # type: ignore[return-value]


def main() -> None:
    """train.json ve test.json için NLP temizleme hattını çalıştırır."""
    clean_train = preprocess_dataset(RAW_TRAIN_PATH, CLEAN_TRAIN_PATH)
    clean_test = preprocess_dataset(RAW_TEST_PATH, CLEAN_TEST_PATH)

    with RAW_TRAIN_PATH.open("r", encoding="utf-8") as fh:
        raw_train = json.load(fh)
    raw_unique = len({ing for r in raw_train for ing in r["ingredients"]})
    canon_unique = len({ing for r in clean_train for ing in r["ingredients"]})
    reduction = (1.0 - canon_unique / raw_unique) * 100.0 if raw_unique else 0.0

    print(f"clean_train.json -> {len(clean_train)} tarif ({CLEAN_TRAIN_PATH})")
    print(f"clean_test.json  -> {len(clean_test)} tarif ({CLEAN_TEST_PATH})")
    print(f"Benzersiz malzeme: {raw_unique} -> {canon_unique} (%{reduction:.1f} azalma)")


if __name__ == "__main__":
    main()
