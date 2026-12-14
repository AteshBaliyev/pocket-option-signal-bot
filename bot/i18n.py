"""Multi-language JSON translation loader and formatting helper."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from config import SUPPORTED_LANGUAGES

logger = logging.getLogger(__name__)


class _SafeFormatDict(dict[str, object]):
    """Prevents KeyError if a translation string has missing format keys."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class Translator:
    """Loads all locale JSON dictionaries and renders localized messages safely."""

    def __init__(self, locales_dir: Path | None = None, default_lang: str = "en") -> None:
        self.locales_dir = locales_dir or (Path(__file__).resolve().parent.parent / "locales")
        self.default_lang = default_lang if default_lang in SUPPORTED_LANGUAGES else "en"
        self._translations: dict[str, dict[str, str]] = {}
        self.reload()

    def reload(self) -> None:
        """Load every configured locale file from disk."""
        loaded: dict[str, dict[str, str]] = {}
        for lang_code in SUPPORTED_LANGUAGES:
            file_path = self.locales_dir / f"{lang_code}.json"
            if not file_path.exists():
                logger.warning("Missing locale file: %s", file_path)
                continue
            with file_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                loaded[lang_code] = {str(k): str(v) for k, v in data.items()}
        self._translations = loaded

    @property
    def available_languages(self) -> tuple[str, ...]:
        """Return loaded language codes."""
        return tuple(self._translations.keys())

    def t(self, lang: str | None, key: str, **kwargs: object) -> str:
        """Return formatted localized string for `lang` and `key` with safe fallback."""
        lang_code = (lang or self.default_lang).lower()
        catalog = self._translations.get(lang_code) or self._translations.get(self.default_lang, {})
        template = catalog.get(key)
        if template is None:
            template = self._translations.get("en", {}).get(key, key)
        if not kwargs:
            return template
        return template.format_map(_SafeFormatDict(kwargs))
