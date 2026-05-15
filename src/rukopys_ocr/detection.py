from __future__ import annotations

import cv2
import numpy as np

from rukopys_ocr.schemas import BoundingBox, TextRegion


class ContourTextDetector:
    """Lightweight fallback detector for dark handwritten regions on bright paper."""

    def __init__(self, min_region_area: int = 600, default_region_type: str = "handwritten_text"):
        self.min_region_area = min_region_area
        self.default_region_type = default_region_type

    def detect(self, image: np.ndarray) -> list[TextRegion]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            35,
            15,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5))
        connected = cv2.dilate(binary, kernel, iterations=1)
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions: list[TextRegion] = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            bbox = BoundingBox(x=x, y=y, width=width, height=height)
            if bbox.area < self.min_region_area:
                continue
            confidence = min(0.95, max(0.1, bbox.area / float(image.shape[0] * image.shape[1])))
            regions.append(
                TextRegion(
                    bbox=bbox,
                    region_type=self.default_region_type,
                    confidence=confidence,
                )
            )

        return sorted(regions, key=lambda region: (region.bbox.y, region.bbox.x))
