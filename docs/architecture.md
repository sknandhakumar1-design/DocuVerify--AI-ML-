# DocuGuard AI — Architecture

## System Overview

DocuGuard AI is a modular, end-to-end machine learning system for document analysis. It combines three independent ML/DL modules into a single API.

## Module Architecture

### Module 1: Forgery Detection (Deep Learning)

```
Input Image
    ├── [RGB Stream] → ResNet50 (pretrained, fine-tuned) → Feature Vector (2048-dim)
    │                                                              │
    └── [ELA Stream] → Lightweight CNN (3 conv blocks) → Feature Vector (128-dim)
                                                               │
                                                    ┌─────────────────────┐
                                                    │   Feature Fusion     │
                                                    │  Concat(2048, 128)   │
                                                    │  → FC(2176, 256)     │
                                                    │  → ReLU → Dropout    │
                                                    │  → FC(256, 2)        │
                                                    │  → Softmax           │
                                                    └──────────┬──────────┘
                                                               │
                                                    ┌──────────▼──────────┐
                                                    │  Grad-CAM Heatmap   │
                                                    │  (Explainability)   │
                                                    └─────────────────────┘
```

**Key Concepts:**
- **ELA (Error Level Analysis)**: Re-saves image at specific JPEG quality and computes pixel difference. Tampered regions show different compression artifacts.
- **Transfer Learning**: ResNet50 pretrained on ImageNet provides powerful feature extraction. We freeze early layers (generic features like edges) and fine-tune later layers (task-specific features).
- **Grad-CAM**: Generates visual heatmaps showing WHERE the model detected tampering.

### Module 2: Invoice OCR (Computer Vision + NLP)

```
Input Image → Preprocessing → OCR Engine → Raw Text → Field Parser → Structured Data
                  │                │                         │
            ┌─────┤          ┌─────┤                   ┌─────┤
            │ Deskew         │ PaddleOCR               │ Regex Patterns
            │ Denoise        │ (primary)               │ (Amount, Date)
            │ CLAHE          │                         │ Heuristics
            │ Binarize       │ Tesseract               │ (Vendor Name)
            └────────        │ (fallback)              │ Table Detection
                             └─────────                └── (Line Items)
```

### Module 3: Expense Analysis (ML + NLP)

```
Extracted Invoice Data
    │
    ├── Text Description → TF-IDF Vectorizer → XGBoost Classifier → Category
    │                                                                (FOOD, TRANSPORT, etc.)
    │
    └── Amount + Features → RobustScaler → Isolation Forest → Anomaly Score
                                                               (Normal / Suspicious)
```

## Data Flow

```
User Upload → FastAPI → [Module 1: Forgery Check]
                    │
                    ├──→ [Module 2: OCR Extraction]
                    │          │
                    │          └──→ [Module 3: Expense Analysis]
                    │                       │
                    └───────────────────────▼
                              Risk Assessment
                              (Combined Score)
                                    │
                                    ▼
                            JSON Response
                    (Forgery + Invoice + Category + Anomaly + Risk)
```

## Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Deep Learning | PyTorch + torchvision | CNN training and inference |
| Machine Learning | scikit-learn, XGBoost | Classification, anomaly detection |
| OCR | PaddleOCR, Tesseract | Text extraction from images |
| NLP | TF-IDF, (optional) HuggingFace | Text classification |
| Image Processing | OpenCV, Pillow | Preprocessing, ELA |
| API | FastAPI + Pydantic | REST endpoints |
| Deployment | Docker | Containerization |
