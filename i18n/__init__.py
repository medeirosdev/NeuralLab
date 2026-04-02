# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Internationalization System
# ==============================================================================

from i18n.en import STRINGS as EN_STRINGS
from i18n.pt_br import STRINGS as PT_BR_STRINGS


class I18N:
    """Simple internationalization manager."""

    LANGUAGES = {
        "en": EN_STRINGS,
        "pt_br": PT_BR_STRINGS,
    }

    LANGUAGE_NAMES = {
        "en": "English",
        "pt_br": "Português (BR)",
    }

    def __init__(self, lang="en"):
        self._lang = lang
        self._strings = self.LANGUAGES.get(lang, EN_STRINGS)

    @property
    def language(self):
        return self._lang

    def set_language(self, lang):
        """Switch language at runtime."""
        if lang in self.LANGUAGES:
            self._lang = lang
            self._strings = self.LANGUAGES[lang]

    def toggle_language(self):
        """Toggle between available languages."""
        keys = list(self.LANGUAGES.keys())
        idx = keys.index(self._lang)
        next_lang = keys[(idx + 1) % len(keys)]
        self.set_language(next_lang)
        return next_lang

    def t(self, key, **kwargs):
        """Translate a key, with optional format arguments."""
        text = self._strings.get(key, key)
        if kwargs:
            try:
                text = text.format(**kwargs)
            except (KeyError, IndexError):
                pass
        return text
