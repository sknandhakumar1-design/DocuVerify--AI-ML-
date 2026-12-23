# DocuVerify

### AI-Powered Document Intelligence & Verification Platform

> **Analyze Documents. Examine Evidence. Make Informed Decisions.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=0F172A)
![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-6-646CFF?logo=vite&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-3.4-0F766E?logo=tailwindcss&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-stdlib-003B57?logo=sqlite&logoColor=white)

---

## Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [Application Screens](#3-application-screens)
4. [System Architecture](#4-system-architecture)
5. [Technology Stack](#5-technology-stack)
6. [Project Structure](#6-project-structure)
7. [Installation Instructions](#7-installation-instructions)
8. [Running the Application](#8-running-the-application)
9. [Verification Pipeline](#9-verification-pipeline)
10. [Current Model Limitations](#10-current-model-limitations)
11. [Testing](#11-testing)
12. [Roadmap](#12-roadmap)
13. [Responsible Use](#13-responsible-use)
14. [Author](#14-author)

---

## 1. Project Overview

**DocuVerify** is a full-stack document authenticity, forensics, and verification platform built by upgrading and extending the cloned **DocuGuard-AI** repository with a FastAPI v2 backend, SQLite persistence, PDF rasterization, explainable PDF reports, cross-document comparison, and a custom React + TypeScript SaaS workspace.

Rather than hiding missing models behind mock outputs or hardcoded scores, DocuVerify is engineered around **evidence transparency**:
- Every analysis step independently reports whether it **completed**, was **unavailable**, was **not applicable**, or **failed**.
- Deterministic validation rules, forensic JPEG **Error Level Analysis (ELA)** signals, text extraction results, and learned ML model predictions are kept strictly separate.
- When trained model checkpoints are absent, DocuVerify explicitly reports **`INCONCLUSIVE`** instead of fabricating confidence scores or authenticity verdicts.

---

## 2. Key Features

| Capability | Status Out of the Box | Notes |
|------------|-----------------------|-------|
| **Document Upload & Validation** | Working | Drag-and-drop upload, extension allowlist, streamed size limit enforcement (`configs/api_config.yaml`), `%PDF-` signature check, and Pillow image decodability check. |
| **Document Integrity & SHA-256 Hashing** | Working | Computes and persists a SHA-256 digest, dimensions/page count, format, and size for every uploaded file. |
| **Digital PDF Text Extraction** | Working | Extracts embedded text via `pypdf` and routes it through the shared `InvoiceParser`. |
| **PDF Page Rasterization** | Working | Safe, resource-bounded PDF-to-image rendering via `pypdfium2` (page limit, DPI clamp `72–300`, max dimension clamp, automatic temp-dir cleanup). |
| **JPEG Error Level Analysis (ELA)** | Working | Pure Pillow + NumPy ELA map, pixel statistics, and 4×4 compression-variance region analysis on images and rasterized PDF page 1. |
| **Document Comparison & Discrepancy Check** | Working | Two-document upload reusing the shared extraction pipeline + `InvoiceParser` + `RapidFuzz` matching (matched, inconsistent, mismatched, missing). |
| **Explainable Verification Reports & PDF Export** | Working | Structured breakdown separating ML, ELA, extraction, and deterministic rules; downloadable PDF generated via `ReportLab`. |
| **Verification History & Persistence** | Working | Local SQLite storage (`data/docuverify.db`) with wildcard-safe search, outcome/risk filters, client-side sorting, and record deletion. |
| **Dashboard & Runtime Diagnostics** | Working | Real KPI aggregates computed from SQLite alongside live installed-library and model-weight probes. |
| **OCR for Images & Scanned PDFs** | Optional | Uses `ImagePreprocessor` + `OCRExtractor` (PaddleOCR primary / Tesseract fallback). Requires installing `opencv-python` and an OCR engine. |
| **ML Forgery Detection CNN & Grad-CAM** | Requires Trained Weights | Dual-stream ResNet50 + ELA CNN with Grad-CAM implemented and tested; activates automatically when `models/forgery_detector_best.pth` is present. |
| **Expense Categorization (TF-IDF + XGBoost)** | Requires Trained Artifacts | Loads `models/expense_categorizer.joblib` or `models/categorizer/<model>_categorizer.joblib` + `tfidf_vectorizer.joblib` when trained. |
| **Anomaly Detection (Isolation Forest)** | Requires Trained Artifacts | Loads `models/anomaly_detector.joblib` (or under `models/anomaly_detector/`) when trained. |

---

## 3. Application Screens

| Screen | Route | Purpose |
|--------|-------|---------|
| **Overview / Dashboard** | `#/dashboard` | Live verification metrics, runtime engine readiness bar, daily processing volume chart, risk level distribution, and recent activity table. |
| **Document Verification** | `#/verify` | Drag-and-drop upload desk with format/size validation, live image/PDF preview (with lightbox), upload progress bar, and 5-stage pipeline reference. |
| **Verification Results** | `#/results/<id>` | Verdict banner with explicit inconclusive explanation, 6-stage execution breakdown, SHA-256 metadata, separated ML/Grad-CAM vs. ELA panels, extracted fields, deterministic rule checks, recommendations, and PDF export. |
| **Document Comparison** | `#/compare` | Side-by-side upload and preview for two related documents (e.g., invoice vs. purchase order), match summary metrics, filterable field-level diff table, and saved comparison history. |
| **Verification History** | `#/history` | Searchable, filterable, sortable audit table of persisted runs with quick PDF export and delete actions. |
| **PDF Reports** | `#/reports` | Dedicated export center to inspect saved analyses and download ReportLab PDF verification reports. |
| **Settings & Diagnostics** | `#/settings` | Persisted preferences (ELA quality, scale, OCR confidence floor, heatmap/raw-text/history toggles) and live model/package availability diagnostics. |

---

## 4. System Architecture

```mermaid
flowchart TD
    UI["React 18 + TypeScript + Vite + Tailwind CSS\n(frontend/src)"] --> API["FastAPI v2 Backend\n(src/api/main.py, routes.py, verify_routes.py)"]
    API --> PIPE["Verification Orchestrator\n(src/services/document_pipeline.py)"]
    API --> CMP["Document Comparator\n(src/services/document_comparator.py)"]
    API --> PDFR["PDF Report Generator\n(src/services/report_generator.py)"]

    PIPE --> PDFU["PDF Processing\npypdf + pypdfium2 (pdf_utils.py)"]
    PIPE --> ELA["ELA Forensic Analysis\nPillow + NumPy (forgery_detection/ela.py)"]
    PIPE --> OCR["OCR & Field Parsing\nOCRExtractor + InvoiceParser (src/ocr/)"]
    PIPE --> DET["Deterministic Validation\nIntegrity, SHA-256, Math, Date, Fields"]
    PIPE --> ML["ML Inference (when checkpoints exist)\nResNet50+ELA CNN + Grad-CAM | Categorizer | Anomaly Detector"]

    CMP --> OCR
    CMP --> FUZZ["RapidFuzz Matching"]

    PIPE --> DB[("SQLite Persistence\ndata/docuverify.db")]
    CMP --> DB
    PDFR --> DB
    DB --> UI
```

---

## 5. Technology Stack

| Layer | Technologies Used |
|-------|-------------------|
| **Frontend** | React 18, TypeScript 5.7, Vite 6, Tailwind CSS 3.4, Lucide React |
| **Backend** | Python 3.9+, FastAPI, Pydantic v2, Uvicorn, PyYAML, `python-multipart` |
| **AI / ML** | PyTorch, torchvision, scikit-learn, XGBoost, Pillow, NumPy, Matplotlib |
| **Document Processing** | `pypdf`, `pypdfium2`, ReportLab, RapidFuzz |
| **Storage** | SQLite (`sqlite3` standard library) |
| **Testing** | pytest, FastAPI `TestClient` (`httpx`), TypeScript (`tsc -b`) |

*Optional dependencies declared in `requirements.txt` for full ML/OCR training and scanned documents include `opencv-python`, `paddlepaddle`, `paddleocr`, `pytesseract`, `pdf2image`, `lightgbm`, and `transformers`.*

---

## 6. Project Structure

```text
DocuVerify--AI-ML-/
├── configs/
│   ├── api_config.yaml           # Upload limits, allowed extensions, CORS, model paths
│   └── model_config.yaml         # Model & training hyperparameters
├── data/
│   └── README.md                 # FindItAgain & optional dataset setup instructions
├── docs/
│   └── architecture.md           # Original architecture notes
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── tailwind.config.js
│   ├── tsconfig.json
│   ├── vite.config.ts
│   └── src/
│       ├── api/client.ts         # REST client, XHR upload progress, PDF download
│       ├── components/
│       │   ├── comparison/       # ComparisonTable
│       │   ├── layout/           # Sidebar (navy rail + mobile drawer)
│       │   ├── reports/          # MlPredictionsPanel, ElaForensicsPanel, ChecksPanel, ExtractedFieldsPanel
│       │   ├── ui/               # Badge, PageHeader, EmptyState, ErrorBanner, LoadingState
│       │   └── verification/     # FileDropzone, DocumentPreview
│       ├── constants/            # Navigation & allowed file extension constants
│       ├── hooks/                # useHashRoute
│       ├── pages/                # Dashboard, Verify, Results, Compare, History, Reports, Settings
│       ├── styles/tokens.css     # Semantic CSS design tokens
│       ├── types/api.ts          # Shared TypeScript API contracts
│       ├── utils/format.ts       # Formatting helpers
│       ├── App.tsx
│       └── main.tsx
├── models/
│   └── README.md                 # Expected checkpoint locations (weights gitignored)
├── scripts/
│   ├── download_data.py          # Dataset download helper
│   └── train_all.py              # CLI training script (FindItAgain default)
├── src/
│   ├── api/
│   │   ├── main.py               # FastAPI app factory, CORS, /health, SPA serving
│   │   ├── routes.py             # Core preserved /api/v1 endpoints
│   │   ├── schemas.py            # Pydantic request/response schemas
│   │   └── verify_routes.py      # Dashboard, history, PDF report, comparison, settings routes
│   ├── expense_analysis/         # FeatureEngineer, ExpenseCategorizer, AnomalyDetector
│   ├── forgery_detection/        # ELA, FindItAgain/CASIA datasets, CustomCNN, ForgeryDetector, GradCAM, Trainer, Predictor
│   ├── ocr/                      # ImagePreprocessor, OCRExtractor, InvoiceParser (lazy imports)
│   ├── services/
│   │   ├── document_comparator.py
│   │   ├── document_pipeline.py
│   │   ├── history_store.py
│   │   ├── pdf_utils.py
│   │   └── report_generator.py
│   ├── utils/                    # Image & visualization utilities
│   ├── config.py                 # YAML config manager
│   └── configs.py                # Legacy central config dict used by ML modules
├── tests/                        # Unit, security, PDF, pipeline & API integration tests
├── .env.example                  # Environment variable template
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 7. Installation Instructions

The commands below are verified for **Windows PowerShell**:

```powershell
# 1. Clone the repository
git clone https://github.com/sknandhakumar1-design/DocuVerify--AI-ML-.git
cd DocuVerify--AI-ML-

# 2. Create and activate a Python virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install backend dependencies
pip install -r requirements.txt

# 4. Install frontend dependencies (uses npm + frontend/package-lock.json)
cd frontend
npm ci
cd ..
```

> **Note for GPU PyTorch:** Install CUDA-matched `torch` and `torchvision` wheels from PyTorch's official index if you plan to train the forgery detector locally.

> **Optional environment configuration:** Copy `.env.example` to `.env` to override `API_HOST`, `API_PORT`, `LOG_LEVEL`, `DOCUVERIFY_DB_PATH`, or `DOCUVERIFY_CORS_ORIGINS`.

---

## 8. Running the Application

### Option A — Single-Server Production Mode (Recommended)

Build the React frontend once, then serve both the UI and API from FastAPI on port `8000`:

```powershell
cd frontend
npm run build
cd ..
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

- **Application UI:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **ReDoc API Docs:** `http://127.0.0.1:8000/redoc`
- **Health & Runtime Diagnostics:** `http://127.0.0.1:8000/health`

### Option B — Separate Development Servers (Hot Reload)

Terminal 1 (Backend):
```powershell
python -m uvicorn src.api.main:app --reload --port 8000
```

Terminal 2 (Frontend — proxies `/api` and `/health` to `http://127.0.0.1:8000`):
```powershell
cd frontend
npm run dev
```

- **Dev UI:** `http://localhost:5173`
- **API Docs:** `http://localhost:8000/docs`

### Core API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service status, model availability flags, and runtime engine probe |
| `POST` | `/api/v1/full-analysis` | Complete 6-stage verification pipeline + SQLite persistence |
| `POST` | `/api/v1/detect-forgery` | Forgery CNN + Grad-CAM (`503` when model weights are missing) |
| `POST` | `/api/v1/extract-invoice` | Structured field extraction (`pypdf` for digital PDFs, OCR for scans) |
| `POST` | `/api/v1/analyze-expense` | Extraction + categorization + anomaly detection |
| `POST` | `/api/v1/compare-documents` | Cross-document consistency check (`file_a`, `file_b`) |
| `GET` | `/api/v1/dashboard/stats` | Real SQLite-backed summary metrics |
| `GET` | `/api/v1/history` | Search and filter verification history |
| `GET` / `DELETE` | `/api/v1/history/{id}` | Fetch full report or delete record |
| `GET` | `/api/v1/reports/{id}/pdf` | Download explainable verification report PDF |
| `GET` / `PUT` | `/api/v1/settings/preferences` | Read or update persisted preferences |
| `GET` | `/api/v1/settings/runtime` | Live dependency/model diagnostics and preferences |

---

## 9. Verification Pipeline

Every call to `/api/v1/full-analysis` executes six clearly separated stages:

1. **ML Forgery Prediction** — Runs the cached dual-stream ResNet50 + ELA CNN with Grad-CAM when `models/forgery_detector_best.pth` exists.
2. **ELA Forensic Signal** — Computes JPEG re-compression difference statistics, heatmap PNG, and 4×4 grid outlier regions on images or rasterized PDF page 1 (`pypdfium2`).
3. **OCR / Text Extraction** — Extracts embedded text via `pypdf` for digital PDFs, or uses `ImagePreprocessor` + `OCRExtractor` when installed for images and scanned PDFs.
4. **Deterministic Validation** — Checks file format/size policy, SHA-256 recording, image resolution, arithmetic consistency (`subtotal + tax ≈ total`), date sanity, and key-field completeness.
5. **Expense Categorization** — Runs the TF-IDF + XGBoost classifier when trained artifacts exist.
6. **Anomaly Detection** — Runs the Isolation Forest + RobustScaler detector when trained artifacts exist and a total amount is extracted.

### Stage Status Definitions

| Status | Meaning |
|--------|---------|
| `COMPLETED` | The stage executed successfully on the uploaded document. |
| `UNAVAILABLE` | Required trained model weights or optional runtime packages are missing. |
| `NOT APPLICABLE` | A prerequisite input is absent (e.g., no monetary total extracted for anomaly scoring). |
| `ERROR` | Execution failed (e.g., corrupt checkpoint or rendering error); no fake output is returned. |

### Why `INCONCLUSIVE` Is Returned

When none of the trained ML verification models (`forgery_detector`, `expense_categorizer`, `anomaly_detector`) execute and no deterministic rule fails, DocuVerify returns **`INCONCLUSIVE`** with `risk_score_available: false`. Neither JPEG ELA variance nor successful text extraction can prove that a document is authentic or forged.

---

## 10. Current Model Limitations

- **No trained forgery CNN checkpoint is included** (`models/forgery_detector_best.pth` is not present).
- **No trained expense categorizer artifacts are included** (`expense_categorizer.joblib` / `models/categorizer/*_categorizer.joblib` and `tfidf_vectorizer.joblib` are not present).
- **No trained anomaly detector artifacts are included** (`anomaly_detector.joblib` / `models/anomaly_detector/anomaly_detector.joblib` are not present).
- **The FindItAgain dataset has not been downloaded**, and **full model training has not been performed**.
- **ELA is a forensic signal, not definitive proof of manipulation** — high-contrast text, resizing, and repeated JPEG saves can all cause elevated error levels.
- **PDF visual ELA covers page 1** (bounded at 150 DPI for predictable latency and memory).
- **Scanned PDFs without an embedded text layer** require optional OCR packages (`opencv-python` plus `paddleocr` or `pytesseract` with the Tesseract binary).
- **ReportLab PDF export uses built-in `Helvetica`** (normalizing `₹` to `INR `); non-Latin scripts require embedding a Unicode TTF font.

---

## 11. Testing

Run the backend test suite:
```powershell
python -m pytest -v
```

Run the frontend TypeScript check and production build:
```powershell
cd frontend
npm run build
```

### Verified Test Results

- **Backend (`python -m pytest -v`):** **70 passed, 4 skipped, 0 failed**
  - The 4 skipped tests are `TestImagePreprocessor` tests that require optional `opencv-python` (`cv2`), which is not installed in the current environment.
- **Frontend (`tsc -b && vite build`):** **Passed** cleanly with zero TypeScript errors.

---

## 12. Roadmap *(Planned — Not Yet Implemented)*

- Train, evaluate, and validate the dual-stream ResNet50 + ELA forgery detection model on **FindItAgain** (precision, recall, F1, AUC-ROC, confusion matrix).
- Add validated OCR support for scanned receipts and invoices.
- Expand visual forensics to multi-page PDF documents.
- Add richer model evaluation visualizations and calibration checks.
- Add containerized deployment polish, CI checks, and runtime monitoring.

---

## 13. Responsible Use

DocuVerify is an **analysis and decision-support tool**. Its automated outputs, forensic signals, rule checks, and future ML predictions are **not definitive legal or forensic proof** of document authenticity or fraud. Always combine platform results with qualified human review and authoritative source verification.

---

## 14. Author

**Nandha Kumar S K**  
B.Tech Artificial Intelligence & Data Science  
GitHub: [https://github.com/sknandhakumar1-design](https://github.com/sknandhakumar1-design)
