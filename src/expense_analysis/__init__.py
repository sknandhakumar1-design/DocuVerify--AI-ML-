"""
DocuGuard AI — Expense Analysis Package.

This package provides three core capabilities:

1. **Feature Engineering** (``feature_engineer``)
   Transforms raw invoice / OCR output into numerical feature vectors
   suitable for machine-learning models.

2. **Expense Categorisation** (``categorizer``)
   Classifies each expense into one of ten business categories using
   either a traditional ML pipeline (XGBoost / Random Forest / Logistic
   Regression) or a deep-learning pipeline (DistilBERT fine-tuning —
   a form of **transfer learning** where a pre-trained language model
   is adapted to our domain-specific classification task).

3. **Anomaly Detection** (``anomaly_detector``)
   Flags suspicious transactions via Isolation Forest, Autoencoder-based
   reconstruction error, or a hybrid ensemble of both.

Usage
-----
>>> from src.expense_analysis import (
...     FeatureEngineer,
...     ExpenseCategorizer,
...     AnomalyDetector,
... )
"""

from __future__ import annotations

# ── Feature Engineering ──────────────────────────────────────
from src.expense_analysis.feature_engineer import FeatureEngineer

# ── Categorisation (ML) ──────────────────────────────────────
from src.expense_analysis.categorizer import ExpenseCategorizer

# ── Anomaly Detection ────────────────────────────────────────
from src.expense_analysis.anomaly_detector import (
    AnomalyDetector,
    HybridDetector,
)

# ── Optional deep-learning imports (graceful degradation) ────
try:
    from src.expense_analysis.categorizer import BERTCategorizer
except ImportError:
    BERTCategorizer = None  # type: ignore[assignment,misc]

try:
    from src.expense_analysis.anomaly_detector import AutoencoderDetector
except ImportError:
    AutoencoderDetector = None  # type: ignore[assignment,misc]


__all__ = [
    "FeatureEngineer",
    "ExpenseCategorizer",
    "BERTCategorizer",
    "AnomalyDetector",
    "AutoencoderDetector",
    "HybridDetector",
]
