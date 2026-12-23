"""
DocuGuard AI — Feature Engineering for Expense Analysis.

This module transforms raw invoice / OCR data into dense numerical
feature vectors that can be consumed by downstream ML classifiers
(``ExpenseCategorizer``) or anomaly detectors (``AnomalyDetector``).

Pipeline overview
-----------------
1. **Text features** — TF-IDF over transaction descriptions.
2. **Amount features** — binning, log-transform, magnitude flags.
3. **Temporal features** — day-of-week, weekend flag, week-of-month, …
4. **Vendor features** — known-category look-up, name heuristics.
5. ``build_feature_vector`` — concatenates all of the above into a
   single 1-D numpy array for one record.
6. ``transform`` — vectorises a whole list of records into a 2-D matrix.

Transfer-learning note
~~~~~~~~~~~~~~~~~~~~~~
TF-IDF is *not* transfer learning by itself, but when we later feed
these features into an XGBoost model **or** combine them with DistilBERT
embeddings, the *representation learned from a large corpus* acts as a
transferred prior — the model does not have to learn word semantics
from scratch.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ── scikit-learn for TF-IDF ─────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer

# ── joblib for model persistence ─────────────────────────────
import joblib

# ── Project-level configuration ──────────────────────────────
from src.configs import CONFIG, MODELS_DIR

logger = logging.getLogger(__name__)

# Convenience aliases pulled from config
_FE_CFG: Dict[str, Any] = CONFIG["feature_engineering"]
_CATEGORIES: List[str] = CONFIG["expense_categories"]
_VENDOR_MAP: Dict[str, str] = CONFIG["vendor_category_map"]


# ══════════════════════════════════════════════════════════════
# FeatureEngineer
# ══════════════════════════════════════════════════════════════
class FeatureEngineer:
    """Builds numerical feature vectors from raw invoice dictionaries.

    Each invoice dict is expected to have (at minimum)::

        {
            "description": str,   # free-text transaction description
            "amount": float,      # transaction amount
            "date": str | datetime,  # transaction date/time
            "vendor_name": str,   # vendor / merchant name
        }

    Missing keys are handled gracefully — their features are filled with
    sensible defaults (zeros / unknowns).

    Args:
        tfidf_max_features: Maximum vocabulary size for TF-IDF.
        tfidf_ngram_range: N-gram range, e.g. ``(1, 2)`` for unigrams
            and bigrams.
        tfidf_model_path: Where to persist / load the fitted vectoriser.

    Example:
        >>> fe = FeatureEngineer()
        >>> fe.fit_tfidf(["grocery store milk", "uber ride downtown"])
        >>> vec = fe.build_feature_vector({
        ...     "description": "uber ride to airport",
        ...     "amount": 42.50,
        ...     "date": "2025-06-15 14:30:00",
        ...     "vendor_name": "Uber",
        ... })
        >>> vec.shape
        (117,)
    """

    # ── construction ─────────────────────────────────────────
    def __init__(
        self,
        tfidf_max_features: int = _FE_CFG["tfidf_max_features"],
        tfidf_ngram_range: Tuple[int, int] = tuple(_FE_CFG["tfidf_ngram_range"]),
        tfidf_model_path: Optional[Union[str, Path]] = _FE_CFG["tfidf_model_path"],
    ) -> None:
        self.tfidf_max_features = tfidf_max_features
        self.tfidf_ngram_range = tfidf_ngram_range
        self.tfidf_model_path = Path(tfidf_model_path) if tfidf_model_path else None

        # The TfidfVectorizer is *not* fitted yet; call ``fit_tfidf``
        # or ``load_tfidf`` before using text features.
        self._tfidf: Optional[TfidfVectorizer] = None
        self._is_tfidf_fitted: bool = False

        # Amount binning edges & labels from config
        self._amount_bins: List[float] = _FE_CFG["amount_bins"]
        self._amount_bin_labels: List[str] = _FE_CFG["amount_bin_labels"]

        logger.info(
            "FeatureEngineer initialised  (max_features=%d, ngram=%s)",
            self.tfidf_max_features,
            self.tfidf_ngram_range,
        )

    # ─────────────────────────────────────────────────────────
    # 1. Text features  (TF-IDF)
    # ─────────────────────────────────────────────────────────
    def fit_tfidf(self, corpus: Sequence[str]) -> "FeatureEngineer":
        """Fit the TF-IDF vectoriser on a training corpus.

        Args:
            corpus: Iterable of raw text descriptions.

        Returns:
            ``self`` for method-chaining.

        Raises:
            ValueError: If *corpus* is empty.
        """
        if not corpus:
            raise ValueError("Cannot fit TF-IDF on an empty corpus.")

        self._tfidf = TfidfVectorizer(
            max_features=self.tfidf_max_features,
            ngram_range=self.tfidf_ngram_range,
            min_df=_FE_CFG["tfidf_min_df"],
            max_df=_FE_CFG["tfidf_max_df"],
            sublinear_tf=_FE_CFG["tfidf_sublinear_tf"],
            # Lower-case + strip accents for consistency
            lowercase=True,
            strip_accents="unicode",
            stop_words="english",
        )
        self._tfidf.fit(corpus)
        self._is_tfidf_fitted = True
        logger.info(
            "TF-IDF fitted on %d documents  (vocab size=%d)",
            len(corpus),
            len(self._tfidf.vocabulary_),
        )

        # Persist immediately if a save path is configured
        if self.tfidf_model_path:
            self.save_tfidf(self.tfidf_model_path)

        return self

    def save_tfidf(self, path: Optional[Union[str, Path]] = None) -> None:
        """Serialise the fitted TF-IDF vectoriser with joblib.

        Args:
            path: Destination file.  Falls back to ``self.tfidf_model_path``.
        """
        save_path = Path(path) if path else self.tfidf_model_path
        if save_path is None:
            raise ValueError("No save path specified and no default configured.")
        if self._tfidf is None:
            raise RuntimeError("TF-IDF vectoriser has not been fitted yet.")

        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._tfidf, save_path)
        logger.info("TF-IDF vectoriser saved → %s", save_path)

    def load_tfidf(self, path: Optional[Union[str, Path]] = None) -> None:
        """Load a previously fitted TF-IDF vectoriser.

        Args:
            path: Source file.  Falls back to ``self.tfidf_model_path``.
        """
        load_path = Path(path) if path else self.tfidf_model_path
        if load_path is None or not load_path.exists():
            raise FileNotFoundError(f"TF-IDF model not found at {load_path}")

        self._tfidf = joblib.load(load_path)
        self._is_tfidf_fitted = True
        logger.info("TF-IDF vectoriser loaded ← %s", load_path)

    def extract_text_features(
        self,
        text: str,
        method: str = "tfidf",
    ) -> np.ndarray:
        """Convert a single text description into a numeric vector.

        Args:
            text: Raw transaction description string.
            method: Vectorisation method.  Currently only ``'tfidf'`` is
                supported (future: ``'word2vec'``, ``'bert'``).

        Returns:
            1-D numpy array of shape ``(tfidf_max_features,)``.
        """
        if method != "tfidf":
            raise NotImplementedError(f"Method '{method}' is not yet supported.")

        if not self._is_tfidf_fitted or self._tfidf is None:
            # If TF-IDF is not fitted, return zeros so downstream code
            # doesn't crash — but log a warning.
            logger.warning(
                "TF-IDF not fitted; returning zero vector for text features."
            )
            return np.zeros(self.tfidf_max_features, dtype=np.float32)

        try:
            # TfidfVectorizer.transform expects an iterable of strings.
            sparse_vec = self._tfidf.transform([text])
            return np.asarray(sparse_vec.toarray().flatten(), dtype=np.float32)
        except Exception as exc:
            logger.error("TF-IDF transform failed: %s", exc)
            return np.zeros(self.tfidf_max_features, dtype=np.float32)

    # ─────────────────────────────────────────────────────────
    # 2. Amount features
    # ─────────────────────────────────────────────────────────
    def extract_amount_features(self, amount: Optional[float]) -> np.ndarray:
        """Derive numerical features from a monetary amount.

        Features produced (in order):
            0. ``log_amount``     — ``log1p(|amount|)``  (handles 0 gracefully)
            1. ``amount_magnitude`` — order-of-magnitude bucket (0–5)
            2. ``is_round_number``  — 1 if amount is a round number
            3–N. One-hot amount bin (micro / tiny / … / massive)

        Args:
            amount: The raw transaction amount.  ``None`` or ``NaN``
                values are imputed as 0.

        Returns:
            1-D numpy array of shape ``(3 + len(bin_labels),)``.
        """
        # ── Impute missing / NaN amounts ─────────────────────
        if amount is None or (isinstance(amount, float) and math.isnan(amount)):
            amount = 0.0

        abs_amount: float = abs(float(amount))

        # log1p handles zero gracefully:  log1p(0) = 0
        log_amount: float = math.log1p(abs_amount)

        # Magnitude bucket: 0→<10, 1→<100, 2→<1k, 3→<10k, 4→<100k, 5→≥100k
        if abs_amount < 10:
            magnitude = 0
        elif abs_amount < 100:
            magnitude = 1
        elif abs_amount < 1_000:
            magnitude = 2
        elif abs_amount < 10_000:
            magnitude = 3
        elif abs_amount < 100_000:
            magnitude = 4
        else:
            magnitude = 5

        # Round-number check: divisible by 5 (or 10, 50, 100 …)
        is_round: int = int(abs_amount > 0 and abs_amount % 5 == 0)

        # One-hot encode the amount bin
        bin_index = int(np.digitize(abs_amount, self._amount_bins)) - 1
        # Clamp to valid range
        bin_index = max(0, min(bin_index, len(self._amount_bin_labels) - 1))
        bin_one_hot = np.zeros(len(self._amount_bin_labels), dtype=np.float32)
        bin_one_hot[bin_index] = 1.0

        # Concatenate scalar features + one-hot bin
        scalars = np.array(
            [log_amount, float(magnitude), float(is_round)],
            dtype=np.float32,
        )
        return np.concatenate([scalars, bin_one_hot])

    # ─────────────────────────────────────────────────────────
    # 3. Temporal features
    # ─────────────────────────────────────────────────────────
    def extract_temporal_features(
        self,
        date: Optional[Union[str, datetime]],
    ) -> np.ndarray:
        """Extract calendar / time features from a transaction date.

        Features produced (in order):
            0. ``day_of_week``  — Monday=0 … Sunday=6 (normalised 0–1)
            1. ``is_weekend``   — 1.0 if Saturday/Sunday
            2. ``hour_of_day``  — 0–23 (normalised 0–1)
            3. ``week_of_month`` — 1–5 (normalised 0–1)
            4. ``month``        — 1–12 (normalised 0–1)
            5. ``quarter``      — 1–4  (normalised 0–1)
            6. ``is_month_end`` — 1.0 if last 3 days of the month

        Args:
            date: Transaction datetime as a ``datetime`` object or a
                parseable string.  If ``None`` or un-parseable, returns
                a zero-vector.

        Returns:
            1-D numpy array of shape ``(7,)``.
        """
        NUM_TEMPORAL_FEATURES = 7

        # ── Parse string dates ───────────────────────────────
        if date is None:
            logger.debug("Missing date — returning zero temporal features.")
            return np.zeros(NUM_TEMPORAL_FEATURES, dtype=np.float32)

        if isinstance(date, str):
            dt = self._parse_date_string(date)
            if dt is None:
                return np.zeros(NUM_TEMPORAL_FEATURES, dtype=np.float32)
        else:
            dt = date

        # ── Derive features ──────────────────────────────────
        day_of_week: float = dt.weekday() / 6.0          # 0 = Mon, 1 = Sun
        is_weekend: float = 1.0 if dt.weekday() >= 5 else 0.0
        hour_of_day: float = dt.hour / 23.0 if hasattr(dt, "hour") else 0.0

        # Week of month: day 1–7 → 1, 8–14 → 2, …
        week_of_month: float = min(((dt.day - 1) // 7) + 1, 5) / 5.0

        month: float = dt.month / 12.0
        quarter: float = ((dt.month - 1) // 3 + 1) / 4.0

        # Month-end flag: last 3 calendar days
        import calendar
        last_day = calendar.monthrange(dt.year, dt.month)[1]
        is_month_end: float = 1.0 if dt.day >= (last_day - 2) else 0.0

        return np.array(
            [day_of_week, is_weekend, hour_of_day,
             week_of_month, month, quarter, is_month_end],
            dtype=np.float32,
        )

    # ─────────────────────────────────────────────────────────
    # 4. Vendor features
    # ─────────────────────────────────────────────────────────
    def extract_vendor_features(
        self,
        vendor_name: Optional[str],
    ) -> np.ndarray:
        """Extract features from the vendor / merchant name.

        Features produced (in order):
            0. ``vendor_name_length`` — character count (normalised)
            1. ``has_numbers``       — 1.0 if name contains digits
            2–N. One-hot vendor category (from look-up table in config)

        Args:
            vendor_name: The raw vendor/merchant string.  ``None`` or
                empty string is treated as *unknown*.

        Returns:
            1-D numpy array of shape ``(2 + len(EXPENSE_CATEGORIES),)``.
        """
        num_categories = len(_CATEGORIES)

        if not vendor_name:
            # Unknown vendor → zeros
            return np.zeros(2 + num_categories, dtype=np.float32)

        name_lower = vendor_name.strip().lower()

        # ── Scalar features ──────────────────────────────────
        # Normalise name length: cap at 50 chars for a 0–1 range
        name_length_norm: float = min(len(name_lower), 50) / 50.0
        has_numbers: float = 1.0 if bool(re.search(r"\d", name_lower)) else 0.0

        # ── Category look-up (substring match) ───────────────
        category_vec = np.zeros(num_categories, dtype=np.float32)
        matched_category: Optional[str] = None

        for vendor_key, cat_label in _VENDOR_MAP.items():
            if vendor_key in name_lower:
                matched_category = cat_label
                break  # first match wins

        if matched_category and matched_category in _CATEGORIES:
            cat_idx = _CATEGORIES.index(matched_category)
            category_vec[cat_idx] = 1.0

        scalars = np.array([name_length_norm, has_numbers], dtype=np.float32)
        return np.concatenate([scalars, category_vec])

    # ─────────────────────────────────────────────────────────
    # 5. Build a combined feature vector for ONE record
    # ─────────────────────────────────────────────────────────
    def build_feature_vector(
        self,
        invoice_data: Dict[str, Any],
    ) -> np.ndarray:
        """Concatenate all sub-feature extractors into one vector.

        The final vector layout is::

            [text_features | amount_features | temporal_features | vendor_features]

        Args:
            invoice_data: Dict with keys ``description``, ``amount``,
                ``date``, ``vendor_name``.

        Returns:
            1-D numpy array (float32).
        """
        text_feats = self.extract_text_features(
            invoice_data.get("description", ""),
        )
        amount_feats = self.extract_amount_features(
            invoice_data.get("amount"),
        )
        temporal_feats = self.extract_temporal_features(
            invoice_data.get("date"),
        )
        vendor_feats = self.extract_vendor_features(
            invoice_data.get("vendor_name"),
        )

        combined = np.concatenate(
            [text_feats, amount_feats, temporal_feats, vendor_feats]
        )
        logger.debug(
            "Feature vector built  (dim=%d)  text=%d  amount=%d  "
            "temporal=%d  vendor=%d",
            combined.shape[0],
            text_feats.shape[0],
            amount_feats.shape[0],
            temporal_feats.shape[0],
            vendor_feats.shape[0],
        )
        return combined

    # ─────────────────────────────────────────────────────────
    # 6. Batch transform
    # ─────────────────────────────────────────────────────────
    def transform(
        self,
        invoice_data_list: Sequence[Dict[str, Any]],
    ) -> np.ndarray:
        """Transform a list of invoice dicts into a feature matrix.

        Args:
            invoice_data_list: Sequence of invoice dictionaries.

        Returns:
            2-D numpy array of shape ``(n_samples, n_features)``.
        """
        if not invoice_data_list:
            logger.warning("Empty invoice list — returning empty matrix.")
            return np.empty((0, 0), dtype=np.float32)

        vectors: List[np.ndarray] = []
        for idx, record in enumerate(invoice_data_list):
            try:
                vectors.append(self.build_feature_vector(record))
            except Exception as exc:
                logger.error(
                    "Failed to featurise record %d: %s — skipping.", idx, exc
                )
                # Build a zero-vector with the same dimensionality as
                # a successfully transformed record.
                if vectors:
                    vectors.append(np.zeros_like(vectors[0]))
                # If no successful vector yet, we can't determine dim;
                # the caller will see a shorter matrix.

        if not vectors:
            return np.empty((0, 0), dtype=np.float32)

        matrix = np.vstack(vectors)
        logger.info("Batch transform complete → shape %s", matrix.shape)
        return matrix

    # ─────────────────────────────────────────────────────────
    # Helpers (private)
    # ─────────────────────────────────────────────────────────
    @staticmethod
    def _parse_date_string(date_str: str) -> Optional[datetime]:
        """Try multiple date formats (from config) to parse a string.

        Returns:
            A ``datetime`` object, or ``None`` if no format matched.
        """
        # Try the formats declared in the invoice-parser config first
        for fmt in CONFIG["invoice_parser"]["date_formats"]:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue

        # Fallback: ISO-8601 with optional time component
        for fallback_fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(date_str.strip(), fallback_fmt)
            except ValueError:
                continue

        logger.warning("Could not parse date string: '%s'", date_str)
        return None

    # ─────────────────────────────────────────────────────────
    # repr
    # ─────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        return (
            f"FeatureEngineer(tfidf_fitted={self._is_tfidf_fitted}, "
            f"max_features={self.tfidf_max_features}, "
            f"ngram={self.tfidf_ngram_range})"
        )
