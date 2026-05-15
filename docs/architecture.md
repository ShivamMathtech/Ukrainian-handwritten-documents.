# System Architecture

## Objective

The system converts Ukrainian handwritten document images into structured text predictions suitable for Kaggle submission and downstream government or archival workflows.

## Pipeline

```text
Input Document
      |
      v
Image Preprocessing
      |
      v
Layout / Text Region Detection
      |
      v
Region Classification
      |
      v
OCR / HTR Recognition
      |
      v
Language Correction
      |
      v
Submission CSV / JSON Output
```

## Components

### 1. Image Preprocessing

Implemented in `src/rukopys_ocr/preprocessing.py`.

Responsibilities:

- Resize high-resolution scans
- Denoise paper and ink artifacts
- Optional binarization
- Prepare image tensors for detection and recognition models

### 2. Layout Detection

Implemented in `src/rukopys_ocr/detection.py`.

Current backend:

- Contour-based fallback detector

Production upgrade path:

- YOLO document-region detector
- Detectron2 Mask R-CNN
- Layout-aware transformer models

### 3. Recognition

Implemented in `src/rukopys_ocr/recognition.py`.

Current backend:

- Placeholder recognizer for runnable local demo
- Optional Tesseract adapter

Production upgrade path:

- TrOCR fine-tuned on Ukrainian handwriting
- PaddleOCR handwriting branch
- Vision-language models for difficult regions
- Ensemble decoding with confidence weighting

### 4. Language Correction

Implemented in `src/rukopys_ocr/correction.py`.

Current backend:

- Whitespace normalization

Production upgrade path:

- Ukrainian spell correction
- Transformer-based correction
- Historical spelling normalization
- Retrieval-augmented recognition using similar training snippets

### 5. Submission Generation

Implemented in `src/rukopys_ocr/submission.py`.

The generated CSV uses:

```text
id,prediction
```

Each row corresponds to a document image.

## Training Strategy

1. Pretrain recognition models on silver labels.
2. Fine-tune on high-quality gold labels.
3. Use synthetic augmentation for rotation, blur, contrast, noise, and perspective distortion.
4. Generate pseudo-labels on unlabeled pages.
5. Ensemble detector and recognizer outputs.
6. Optimize by validation Page CER and final competition score.

## Deployment Strategy

The final inference target is a single NVIDIA H100 GPU. The code is structured so heavy models can be loaded once in the pipeline constructor and reused across batched pages.
