
# DeepGuard
## AI-Powered Deepfake Video Detection System

---

## Overview

DeepGuard is an advanced end-to-end deepfake video detection system designed to identify manipulated or synthetically generated media using state-of-the-art artificial intelligence techniques. The system addresses the rapidly increasing threat posed by deepfake technology by providing an intelligent framework for detecting forged visual and audio content with high accuracy and reliability.

The proposed architecture integrates deep learning-based spatial analysis, temporal sequence modelling, and multimodal verification to identify inconsistencies introduced during synthetic media generation. By jointly analyzing visual artifacts and audio authenticity signals, DeepGuard delivers robust and scalable deepfake detection across diverse manipulation techniques and real-world conditions.

The system demonstrates strong generalization capability and achieves approximately **97% validation accuracy** on benchmark datasets, making it suitable for research applications and practical media authentication scenarios.

---

# Problem Statement

Recent advancements in artificial intelligence and generative models have significantly improved the realism of synthetic media generation. Deepfake content has emerged as a critical challenge due to its potential misuse in areas such as misinformation campaigns, identity theft, media manipulation, cybercrime, and reputational attacks.

Traditional manual verification methods have become increasingly inadequate as modern deepfakes exhibit highly realistic facial expressions, voice synthesis, and motion patterns.

DeepGuard automatically determines media authenticity through:

- Spatial visual artifacts
- Temporal facial inconsistencies
- Audio authenticity characteristics
- Cross-modal discrepancies

The system generates:

- Binary classification: REAL or FAKE
- Manipulation confidence score
- Risk assessment level
- Forensic evidence report

---

# Project Objectives

- Design a robust temporal deepfake detection framework using deep neural networks
- Implement reliable face localization and preprocessing mechanisms
- Integrate multimodal analysis through audio and visual processing
- Develop an effective score fusion strategy
- Build a scalable web-based detection platform
- Provide interpretable forensic reports

---

# System Architecture

DeepGuard consists of four major components:

### Video Analysis Pipeline
Processes visual information and extracts discriminative features.

### Audio Analysis Module
Analyzes speech characteristics and identifies synthetic audio patterns.

### Fusion Engine
Combines outputs from multiple modalities into a unified score.

### Web Application and Forensic Reporting Layer
Provides result visualization and report generation.

---

# Detection Workflow

1. Video input acquisition and validation
2. Uniform frame extraction
3. Face localization using MTCNN
4. Image preprocessing and normalization
5. Spatial feature extraction using ResNeXt-50
6. Temporal sequence modelling through LSTM
7. Audio extraction and analysis using Wav2Vec2
8. Multimodal score fusion
9. Manipulation probability estimation
10. Final prediction and forensic report generation

---

# Deep Learning Architecture

### Visual Detection Network

ResNeXt-50 32×4d → LSTM → Fully Connected Layer → REAL / FAKE Classification

### Audio Detection Network

Wav2Vec2 → Binary Classification

### Fusion Strategy

Weighted Linear Fusion → Final Manipulation Score

---

# Dataset Description

- FaceForensics++
- Celeb-DF
- DFDC
- ASVspoof 2019

---

# Performance Analysis

- Validation Accuracy: 97%
- Input Resolution: 224 × 224 pixels
- Sequence Length: 100 frames
- Decision Threshold: 0.50
- Multimodal Detection Support
- Confidence-based Risk Assessment

---

---

# Pre-trained Model

Pre-trained model weights are not included in this repository due to GitHub file-size limitations.

Download the trained model from:

Model Link: https://drive.google.com/drive/folders/10uOjQpJqANVkEsj_zIcg3d8B9uxYmNEP?usp=sharing

After downloading the model, place it inside the following directory:

```text
models/video_model.pth
```


```text
models/audio_model/
```



---

# Key Features

- AI-powered deepfake detection system
- Temporal sequence learning
- Facial feature extraction using deep neural networks
- Audio authenticity verification
- Multimodal decision fusion
- Automated forensic report generation
- Interactive web interface
- Scalable and modular architecture

---

# Applications

- Digital Media Authentication
- Cybersecurity and Digital Forensics
- Social Media Content Verification
- Journalism and Fact Verification
- Identity Fraud Prevention
- Content Moderation Systems
- Misinformation Detection Platforms

---

# Conclusion

DeepGuard presents a comprehensive framework for detecting synthetic media through computer vision, temporal modelling, and audio analysis techniques. Its high detection performance, scalability, and forensic reporting capabilities make it a practical solution for media authenticity verification.
