from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


class DocumentPreprocessor:
    def __init__(self, max_side: int = 1800, denoise: bool = True, binarize: bool = False):
        self.max_side = max_side
        self.denoise = denoise
        self.binarize = binarize

    def load(self, image_path: str) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    def process(self, image: np.ndarray) -> np.ndarray:
        image = self._resize(image)
        if self.denoise:
            image = cv2.fastNlMeansDenoisingColored(image, None, 4, 4, 7, 21)
        if self.binarize:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                11,
            )
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image

    def _resize(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest <= self.max_side:
            return image
        scale = self.max_side / longest
        new_size = (int(width * scale), int(height * scale))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
