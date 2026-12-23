"""
DocuGuard AI — Central Configuration Module.

All hyperparameters, paths, and settings are defined here so that
every other module can `from src.configs import CONFIG` and stay in sync.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# Project paths
# ──────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# Ensure critical directories exist
for _dir in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────
# Master config dict — single source of truth
# ──────────────────────────────────────────────────────────────
CONFIG: dict = {
    # ── Paths ──
    "project_root": str(PROJECT_ROOT),
    "data_dir": str(DATA_DIR),
    "models_dir": str(MODELS_DIR),
    "outputs_dir": str(OUTPUTS_DIR),
    "logs_dir": str(LOGS_DIR),

    # ── Dataset ──
    "dataset": {
        "root_dir": str(DATA_DIR / "CASIA2"),
        "batch_size": 32,
        "num_workers": 4,
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "image_size": 224,
    },

    # ── ELA ──
    "ela": {
        "quality": 90,
        "scale": 10,
    },

    # ── Model ──
    "model": {
        "backbone": "resnet50",
        "pretrained": True,
        "num_classes": 2,
        "dropout": 0.5,
        "freeze_backbone_up_to": "layer2",  # freeze early ResNet layers
    },

    # ── Training ──
    "training": {
        "num_epochs": 30,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "patience": 7,           # early-stopping patience
        "scheduler": "cosine",   # cosine annealing
        "use_amp": True,         # mixed-precision training
    },

    # ── ImageNet normalisation stats ──
    "imagenet_mean": [0.485, 0.456, 0.406],
    "imagenet_std": [0.229, 0.224, 0.225],

    # ── Logging ──
    "log_level": "INFO",

    # ── OCR Pipeline ──
    "ocr": {
        "engine": "paddleocr",          # 'paddleocr' or 'tesseract'
        "language": "en",
        "confidence_threshold": 0.5,    # discard results below this score
        "target_dpi": 300,              # DPI for image resizing
        "use_gpu": False,               # PaddleOCR GPU acceleration
        "max_image_size": 4096,         # max px dimension before downscale
        "pdf_dpi": 300,                 # DPI for PDF rasterisation
        "tesseract_cmd": None,          # path to tesseract binary (if not on PATH)
        "denoise_method": "bilateral",  # 'bilateral' or 'gaussian'
        "binarize_method": "adaptive",  # 'adaptive' or 'otsu'
    },

    # ── Invoice Parser ──
    "invoice_parser": {
        "date_formats": [
            "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%b-%Y",
            "%d %b %Y", "%d %B %Y", "%B %d, %Y", "%b %d, %Y",
            "%m-%d-%Y", "%d.%m.%Y",
        ],
        "currency_symbols": "$€£₹¥",
        "vendor_max_lines": 5,          # top N lines considered for vendor name
        "line_item_confidence": 0.4,    # min confidence for line-item match
    },

    # ──────────────────────────────────────────────────────────
    # Expense Analysis
    # ──────────────────────────────────────────────────────────

    # ── Expense Categories — single source of truth ──
    "expense_categories": [
        "FOOD", "TRANSPORT", "SHOPPING", "UTILITIES",
        "ENTERTAINMENT", "HEALTHCARE", "EDUCATION",
        "RENT", "TRAVEL", "OTHER",
    ],

    # ── Vendor → Category look-up (extensible via JSON/DB) ──
    "vendor_category_map": {
        # FOOD
        "mcdonald": "FOOD", "starbucks": "FOOD", "dominos": "FOOD",
        "subway": "FOOD", "pizza hut": "FOOD", "kfc": "FOOD",
        "zomato": "FOOD", "swiggy": "FOOD", "uber eats": "FOOD",
        "doordash": "FOOD", "grubhub": "FOOD",
        # TRANSPORT
        "uber": "TRANSPORT", "lyft": "TRANSPORT", "ola": "TRANSPORT",
        "shell": "TRANSPORT", "bp": "TRANSPORT", "chevron": "TRANSPORT",
        "indian oil": "TRANSPORT", "metro": "TRANSPORT",
        # SHOPPING
        "amazon": "SHOPPING", "flipkart": "SHOPPING", "walmart": "SHOPPING",
        "target": "SHOPPING", "costco": "SHOPPING", "ikea": "SHOPPING",
        # UTILITIES
        "electric": "UTILITIES", "water bill": "UTILITIES",
        "gas bill": "UTILITIES", "internet": "UTILITIES",
        "airtel": "UTILITIES", "jio": "UTILITIES",
        "vodafone": "UTILITIES", "comcast": "UTILITIES",
        # ENTERTAINMENT
        "netflix": "ENTERTAINMENT", "spotify": "ENTERTAINMENT",
        "disney": "ENTERTAINMENT", "cinema": "ENTERTAINMENT",
        "pvr": "ENTERTAINMENT", "inox": "ENTERTAINMENT",
        # HEALTHCARE
        "apollo": "HEALTHCARE", "pharmacy": "HEALTHCARE",
        "hospital": "HEALTHCARE", "medplus": "HEALTHCARE",
        "1mg": "HEALTHCARE",
        # EDUCATION
        "udemy": "EDUCATION", "coursera": "EDUCATION",
        "university": "EDUCATION", "college": "EDUCATION",
        "school": "EDUCATION",
        # RENT
        "rent": "RENT", "lease": "RENT", "housing": "RENT",
        # TRAVEL
        "makemytrip": "TRAVEL", "booking.com": "TRAVEL",
        "airbnb": "TRAVEL", "indigo": "TRAVEL",
        "air india": "TRAVEL", "emirates": "TRAVEL",
        "marriott": "TRAVEL", "hilton": "TRAVEL",
    },

    # ── Feature Engineering ──
    "feature_engineering": {
        "tfidf_max_features": 100,
        "tfidf_ngram_range": (1, 2),
        "tfidf_min_df": 2,
        "tfidf_max_df": 0.95,
        "tfidf_sublinear_tf": True,
        "amount_bins": [0, 10, 50, 100, 500, 1_000, 5_000, 10_000, float("inf")],
        "amount_bin_labels": [
            "micro", "tiny", "small", "medium",
            "large", "very_large", "huge", "massive",
        ],
        "tfidf_model_path": str(MODELS_DIR / "tfidf_vectorizer.joblib"),
    },

    # ── Expense Categorizer ──
    "categorizer": {
        "model_type": "xgboost",           # 'xgboost' | 'random_forest' | 'logistic_regression'
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "cv_folds": 5,
        "random_state": 42,
        "use_smote": True,
        "model_save_dir": str(MODELS_DIR / "categorizer"),
        # BERT / DL settings
        "bert_model_name": "distilbert-base-uncased",
        "bert_epochs": 3,
        "bert_batch_size": 16,
        "bert_learning_rate": 2e-5,
        "bert_max_length": 128,
        "bert_model_save_dir": str(MODELS_DIR / "bert_categorizer"),
    },

    # ── Anomaly Detector ──
    "anomaly_detector": {
        "model_type": "isolation_forest",
        "contamination": 0.05,
        "n_estimators": 200,
        "random_state": 42,
        "model_save_dir": str(MODELS_DIR / "anomaly_detector"),
        # Autoencoder
        "autoencoder_epochs": 50,
        "autoencoder_batch_size": 32,
        "autoencoder_learning_rate": 1e-3,
        "autoencoder_threshold_percentile": 95.0,
        "autoencoder_model_save_dir": str(MODELS_DIR / "autoencoder_detector"),
        # Hybrid weights
        "hybrid_iso_weight": 0.6,
        "hybrid_ae_weight": 0.4,
    },
}
