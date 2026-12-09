"""Multilingual internationalization (i18n) package.

Supports English (en), Hindi (hi), Telugu (te), Tamil (ta), Kannada (kn), and Marathi (mr)
without external API dependencies, ensuring full offline availability.
"""

from typing import Any
from i18n.domain_terms import (
    CROP_TRANSLATIONS,
    FEATURE_TRANSLATIONS,
    FERTILIZER_TRANSLATIONS,
    SOIL_TRANSLATIONS,
    SUPPORTED_LANGUAGES,
    VALID_LANG_CODES,
)
from i18n.ui_agri import UI_AGRI_TRANSLATIONS
from i18n.ui_core import UI_CORE_TRANSLATIONS
from i18n.ui_docs import UI_DOCS_TRANSLATIONS

ALL_UI_TRANSLATIONS = {**UI_CORE_TRANSLATIONS, **UI_DOCS_TRANSLATIONS, **UI_AGRI_TRANSLATIONS}


def normalize_lang(lang_code: str | None) -> str:
    """Returns a valid supported language code, defaulting to 'en'."""
    if lang_code and lang_code in VALID_LANG_CODES:
        return lang_code
    return "en"


def translate(key: str, lang: str = "en", **kwargs: Any) -> str:
    """Looks up a UI translation key for the given language, falling back to English."""
    lang = normalize_lang(lang)
    entry = ALL_UI_TRANSLATIONS.get(key)
    if not entry:
        return key
    text = entry.get(lang) or entry.get("en") or key
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


def translate_crop(crop_name: str, lang: str = "en") -> str:
    """Translates a crop label (from either crop or fertilizer dataset)."""
    lang = normalize_lang(lang)
    key = str(crop_name).strip().lower()
    entry = CROP_TRANSLATIONS.get(key)
    if not entry:
        return crop_name
    return entry.get(lang) or entry.get("en") or crop_name


def translate_fertilizer(fert_name: str, lang: str = "en") -> str:
    """Translates a fertilizer name."""
    lang = normalize_lang(lang)
    key = str(fert_name).strip()
    entry = FERTILIZER_TRANSLATIONS.get(key)
    if not entry:
        return fert_name
    return entry.get(lang) or entry.get("en") or fert_name


def translate_soil(soil_name: str, lang: str = "en") -> str:
    """Translates a soil texture type."""
    lang = normalize_lang(lang)
    key = str(soil_name).strip()
    entry = SOIL_TRANSLATIONS.get(key)
    if not entry:
        return soil_name
    return entry.get(lang) or entry.get("en") or soil_name


def translate_feature(feature_key: str, lang: str = "en") -> str:
    """Translates a soil/weather feature name."""
    lang = normalize_lang(lang)
    key = str(feature_key).strip().lower()
    entry = FEATURE_TRANSLATIONS.get(key)
    if not entry:
        return feature_key
    return entry.get(lang) or entry.get("en") or feature_key
