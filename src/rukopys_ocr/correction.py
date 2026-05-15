from __future__ import annotations

import re


class UkrainianTextCorrector:
    def __init__(self, enabled: bool = True, normalize_whitespace: bool = True):
        self.enabled = enabled
        self.normalize_whitespace = normalize_whitespace

    def correct(self, text: str) -> str:
        if not self.enabled:
            return text
        corrected = text
        if self.normalize_whitespace:
            corrected = re.sub(r"\s+", " ", corrected)
        return corrected.strip()
