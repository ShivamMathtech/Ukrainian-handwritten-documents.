from __future__ import annotations

from pathlib import Path

from rukopys_ocr.config import load_config
from rukopys_ocr.correction import UkrainianTextCorrector
from rukopys_ocr.detection import ContourTextDetector
from rukopys_ocr.preprocessing import DocumentPreprocessor
from rukopys_ocr.recognition import build_recognizer
from rukopys_ocr.schemas import DocumentPrediction


class DocumentOCRPipeline:
    def __init__(self, config_path: str | Path | None = None):
        self.config = load_config(config_path)

        preprocess_cfg = self.config["preprocessing"]
        detect_cfg = self.config["detection"]
        recognize_cfg = self.config["recognition"]
        correct_cfg = self.config["correction"]

        self.preprocessor = DocumentPreprocessor(
            max_side=preprocess_cfg["max_side"],
            denoise=preprocess_cfg["denoise"],
            binarize=preprocess_cfg["binarize"],
        )
        self.detector = ContourTextDetector(
            min_region_area=detect_cfg["min_region_area"],
            default_region_type=detect_cfg["default_region_type"],
        )
        self.recognizer = build_recognizer(
            backend=recognize_cfg["backend"],
            language=recognize_cfg["language"],
        )
        self.corrector = UkrainianTextCorrector(
            enabled=correct_cfg["enabled"],
            normalize_whitespace=correct_cfg["normalize_whitespace"],
        )

    def predict_image(self, image_path: str | Path) -> DocumentPrediction:
        path = Path(image_path)
        image = self.preprocessor.load(str(path))
        processed = self.preprocessor.process(image)
        regions = self.detector.detect(processed)
        regions = self.recognizer.recognize(processed, regions)
        page_text = "\n".join(region.text for region in regions if region.text.strip())
        page_text = self.corrector.correct(page_text)
        return DocumentPrediction(
            image_id=path.stem,
            image_path=path,
            regions=regions,
            page_text=page_text,
        )
