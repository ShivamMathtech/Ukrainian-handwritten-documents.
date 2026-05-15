from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rukopys_ocr.pipeline import DocumentOCRPipeline


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def collect_images(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir)
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def generate_submission(
    input_dir: str | Path,
    output_csv: str | Path,
    config_path: str | Path | None = None,
) -> pd.DataFrame:
    pipeline = DocumentOCRPipeline(config_path=config_path)
    rows = []
    for image_path in tqdm(collect_images(input_dir), desc="Recognizing documents"):
        prediction = pipeline.predict_image(image_path)
        rows.append({"id": prediction.image_id, "prediction": prediction.to_submission_text()})

    frame = pd.DataFrame(rows)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame
