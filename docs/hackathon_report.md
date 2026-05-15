# AI-Based Ukrainian Handwritten Document Recognition System

## End-to-End OCR + HTR Pipeline

**Competition:** Handwritten to Data 2026  
**Platform:** Kaggle  
**Dataset:** RUKOPYS Dataset  
**Prepared By:** Shivam Singh  
**Domain:** Artificial Intelligence  
**Field:** OCR + Handwritten Text Recognition  
**Year:** 2026  
**Department:** Computer Science Engineering, AI Research and Development

## Certificate

This is to certify that the project entitled **“AI-Based Ukrainian Handwritten Document Recognition System”** has been prepared by **Shivam Singh** as part of the Kaggle Hackathon Project documentation.

This work focuses on developing a scalable and production-ready Artificial Intelligence pipeline for recognizing Ukrainian handwritten documents using Vision Language Models, OCR systems, and deep learning techniques.

## Abstract

The rapid digital transformation of government services requires efficient automated processing of handwritten documents. However, recognizing handwritten Ukrainian text remains challenging because of diverse writing styles, historical orthography, noisy scans, and complex document layouts.

This project presents an end-to-end Artificial Intelligence pipeline for handwritten document understanding using modern OCR and Handwritten Text Recognition techniques. The proposed system uses document layout detection, text region classification, and multimodal recognition models to transcribe handwritten Ukrainian documents accurately.

The solution is designed for the Kaggle competition **“Handwritten to Data 2026”** using the RUKOPYS dataset, which contains archival documents, school homework, student examinations, and national dictation records.

The architecture integrates:

- Layout detection models
- OCR and HTR models
- Vision-language models
- Language-model post-processing
- Retrieval-augmented recognition
- Self-training and pseudo-labeling

The objective is to minimize Character Error Rate and Page Character Error Rate while maintaining deployment efficiency under a single NVIDIA H100 GPU constraint.

## 1. Motivation

Government institutions and archival departments process millions of handwritten documents every year. Manual transcription is expensive, slow, and prone to human error.

Ukraine’s digital transformation initiatives require:

- Fast document digitization
- Archival preservation
- Automated public services
- Historical document understanding
- Intelligent OCR systems

This project aims to develop a practical AI-powered system capable of recognizing handwritten documents in real-world scenarios.

## 2. Introduction

Handwritten Text Recognition is a challenging problem in computer vision and natural language processing. Unlike standard OCR systems, HTR must handle irregular handwriting, historical writing styles, ink noise, page distortions, and multilingual scripts.

The RUKOPYS dataset provides a large Ukrainian handwritten document benchmark. The competition requires region detection, region classification, text transcription, and reading-order preservation.

## 3. Problem Statement

The objective is to develop an AI-based handwritten document recognition system capable of:

1. Detecting handwritten text regions
2. Classifying region types
3. Recognizing Ukrainian handwritten text
4. Handling formulas and tables
5. Producing production-ready predictions

The model must satisfy:

- Open-weight model usage
- Single H100 GPU inference
- High OCR accuracy
- Low Character Error Rate

## 4. Dataset Description

The project uses the RUKOPYS dataset from HuggingFace or competition-provided exports.

| Source | Period | Description |
| --- | --- | --- |
| National Dictation | 2020-2025 | Handwritten dictation pages |
| State Archive | 1919-1935 | Historical archival documents |
| University Exams | 2022-2025 | Student exam papers |
| School Homework | 2022-2025 | Homework pages from schools |

Dataset structure:

- Train split
- Silver split
- Test split
- Metadata JSONL

Each annotation may contain:

- Bounding box
- Region type
- Language
- Legibility
- Text transcription

## 5. System Architecture

The proposed pipeline contains:

1. Image preprocessing
2. Layout detection
3. Region classification
4. Text recognition
5. Language correction
6. Output formatting

```text
Input Document
      |
Preprocessing
      |
Layout Detection
      |
Region Classification
      |
HTR / OCR Recognition
      |
Language Correction
      |
Submission CSV
```

## 6. Models and Technologies

Detection candidates:

- YOLO-style detectors
- Detectron2
- Layout-aware transformer models

OCR and HTR candidates:

- PaddleOCR
- TrOCR
- Open-weight vision-language models
- Fine-tuned handwritten recognition encoders

Language correction candidates:

- Ukrainian spell correction
- Transformer-based correction
- Retrieval-augmented recognition

## 7. Training Strategy

Training workflow:

1. Pretraining on silver split
2. Fine-tuning on gold labels
3. Synthetic data augmentation
4. Pseudo-label generation
5. Ensemble learning

Data augmentation:

- Rotation
- Blur
- Contrast changes
- Noise injection
- Perspective distortion

## 8. Evaluation Metrics

The competition score is calculated using:

```text
Score =
0.15 * DetectionF1
+ 0.05 * ClassificationAccuracy
+ 0.30 * (1 - CER)
+ 0.50 * (1 - PageCER)
```

Metrics:

- Intersection over Union
- Detection F1
- Classification Accuracy
- Character Error Rate
- Page Character Error Rate

## 9. Deployment Strategy

The final inference pipeline must:

- Run on a single NVIDIA H100 GPU
- Use open-weight models only
- Support batch inference
- Generate Kaggle submission CSV

## 10. Future Work

Future improvements may include:

- Multilingual OCR
- Real-time document scanning
- Historical text restoration
- AI-powered archival indexing
- Edge-device deployment

## 11. Conclusion

This project demonstrates a scalable AI system for Ukrainian handwritten document recognition. By combining OCR, HTR, layout analysis, vision-language models, and language correction, the system can automate complex document workflows for government and archival applications.

The proposed solution focuses on accuracy, efficiency, and production readiness.

## 12. References

1. Handwritten to Data Kaggle Competition
2. RUKOPYS Dataset
3. PaddleOCR Documentation
4. TrOCR Research Paper
5. LayoutLM Research Paper
6. Open-weight vision-language model reports
