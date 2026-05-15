from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rukopys_ocr.pipeline import DocumentOCRPipeline


st.set_page_config(
    page_title="Ukrainian HTR System",
    page_icon="📝",
    layout="wide",
)

st.title("AI-Based Ukrainian Handwritten Document Recognition System")
st.caption("End-to-end OCR + HTR pipeline for RUKOPYS-style handwritten documents")

uploaded_file = st.file_uploader(
    "Upload a handwritten document image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as handle:
        handle.write(uploaded_file.getbuffer())
        image_path = Path(handle.name)

    pipeline = DocumentOCRPipeline(ROOT / "configs" / "default.yaml")
    prediction = pipeline.predict_image(image_path)

    left, right = st.columns([1.15, 1])
    with left:
        image = cv2.imread(str(image_path))
        for region in prediction.regions:
            x1, y1, x2, y2 = region.bbox.to_xyxy()
            cv2.rectangle(image, (x1, y1), (x2, y2), (46, 204, 113), 2)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        st.image(Image.fromarray(rgb), caption="Detected text regions", use_container_width=True)

    with right:
        st.subheader("Recognized Text")
        st.text_area("Page transcription", prediction.page_text, height=320)

        st.subheader("Detected Regions")
        for index, region in enumerate(prediction.regions, start=1):
            st.write(
                {
                    "region": index,
                    "bbox": region.bbox.to_xyxy(),
                    "type": region.region_type,
                    "confidence": round(region.confidence, 3),
                    "text": region.text,
                }
            )
else:
    st.info("Upload a document image to run the OCR/HTR pipeline.")
