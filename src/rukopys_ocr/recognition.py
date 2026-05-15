from __future__ import annotations

import cv2
import numpy as np

from rukopys_ocr.schemas import TextRegion


class PlaceholderRecognizer:
    """Recognizer adapter used when no heavy OCR/HTR backend is installed."""

    def __init__(self, language: str = "uk"):
        self.language = language

    def recognize(self, image: np.ndarray, regions: list[TextRegion]) -> list[TextRegion]:
        for index, region in enumerate(regions, start=1):
            crop = self._crop(image, region)
            ink_density = self._ink_density(crop)
            region.text = f"[region_{index}: handwritten Ukrainian text, ink_density={ink_density:.2f}]"
            region.metadata["recognizer"] = "placeholder"
        return regions

    def _crop(self, image: np.ndarray, region: TextRegion) -> np.ndarray:
        x1, y1, x2, y2 = region.bbox.to_xyxy()
        return image[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]

    def _ink_density(self, crop: np.ndarray) -> float:
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray < 180))


class TesseractRecognizer:
    """Optional adapter. Requires the pytesseract package and system Tesseract binary."""

    def __init__(self, language: str = "ukr"):
        import pytesseract

        self.pytesseract = pytesseract
        self.language = language

    def recognize(self, image: np.ndarray, regions: list[TextRegion]) -> list[TextRegion]:
        for region in regions:
            x1, y1, x2, y2 = region.bbox.to_xyxy()
            crop = image[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            region.text = self.pytesseract.image_to_string(rgb, lang=self.language).strip()
            region.metadata["recognizer"] = "tesseract"
        return regions


def build_recognizer(backend: str, language: str):
    if backend == "tesseract":
        return TesseractRecognizer(language=language)
    return PlaceholderRecognizer(language=language)
