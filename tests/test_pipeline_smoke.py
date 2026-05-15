import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rukopys_ocr.pipeline import DocumentOCRPipeline


def test_pipeline_smoke(tmp_path):
    image = np.full((220, 480, 3), 255, dtype=np.uint8)
    cv2.putText(image, "Ukrainian text", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    image_path = tmp_path / "page.png"
    cv2.imwrite(str(image_path), image)

    pipeline = DocumentOCRPipeline(ROOT / "configs" / "default.yaml")
    prediction = pipeline.predict_image(image_path)

    assert prediction.image_id == "page"
    assert isinstance(prediction.page_text, str)
