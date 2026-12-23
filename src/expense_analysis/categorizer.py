"""
DocuGuard AI — Expense Categorisation Module.

Provides two classification approaches:

Approach 1 — **ML Baseline** (``ExpenseCategorizer``)
    A scikit-learn / XGBoost pipeline that takes pre-computed feature
    vectors (from ``FeatureEngineer``) and classifies each expense into
    one of ten categories.  Supports XGBoost, Random Forest, and
    Logistic Regression as back-ends.

Approach 2 — **DL Advanced** (``BERTCategorizer``)
    Fine-tunes HuggingFace's DistilBERT on raw expense descriptions.

    ┌─────────────────────────────────────────────────────────────┐
    │  TRANSFER-LEARNING CONCEPT                                  │
    │                                                             │
    │  DistilBERT is a *distilled* version of BERT — a large      │
    │  Transformer pre-trained on massive English text (Wikipedia  │
    │  + BookCorpus).  During pre-training it learned rich word    │
    │  representations (contextual embeddings).                   │
    │                                                             │
    │  Fine-tuning = taking those pre-trained weights and          │
    │  *continuing* training on our small, domain-specific         │
    │  expense-description dataset.  This is the essence of        │
    │  **transfer learning**: leverage knowledge learned on a      │
    │  large generic corpus and *transfer* it to a specialised     │
    │  task with far fewer labelled examples.                      │
    │                                                             │
    │  Why it works well here:                                     │
    │  • Expense descriptions are natural language → BERT's        │
    │    language understanding transfers directly.                │
    │  • Even with a few hundred labelled expenses, fine-tuning    │
    │    DistilBERT often beats a bag-of-words + tree model.       │
    │  • DistilBERT is 60 % smaller / 60 % faster than BERT-base  │
    │    while retaining 97 % of its language understanding.       │
    └─────────────────────────────────────────────────────────────┘

Both classes expose a uniform ``predict(…) → (category, confidence)``
interface so they can be swapped transparently.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ── scikit-learn ─────────────────────────────────────────────
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score

# ── joblib for persistence ───────────────────────────────────
import joblib

# ── Project config ───────────────────────────────────────────
from src.configs import CONFIG, MODELS_DIR

logger = logging.getLogger(__name__)

# Convenience aliases
_CAT_CFG: Dict[str, Any] = CONFIG["categorizer"]
_CATEGORIES: List[str] = CONFIG["expense_categories"]


# ══════════════════════════════════════════════════════════════
# Helper: build the right sklearn-compatible classifier
# ══════════════════════════════════════════════════════════════
def _build_classifier(model_type: str) -> Any:
    """Instantiate a classifier based on the requested ``model_type``.

    Args:
        model_type: One of ``'xgboost'``, ``'random_forest'``,
            ``'logistic_regression'``.

    Returns:
        An un-fitted scikit-learn-compatible estimator.

    Raises:
        ValueError: If *model_type* is not recognised.
    """
    if model_type == "xgboost":
        # XGBoost integrates with scikit-learn via its sklearn API
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "XGBoost is required for model_type='xgboost'.  "
                "Install it with:  pip install xgboost"
            ) from exc

        return XGBClassifier(
            n_estimators=_CAT_CFG["n_estimators"],
            max_depth=_CAT_CFG["max_depth"],
            learning_rate=_CAT_CFG["learning_rate"],
            random_state=_CAT_CFG["random_state"],
            use_label_encoder=False,
            eval_metric="mlogloss",
            # ── Class-imbalance handling ─────────────────────
            # XGBoost does not accept 'class_weight' directly,
            # but we handle imbalance via SMOTE in ``train()``.
        )

    elif model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=_CAT_CFG["n_estimators"],
            max_depth=_CAT_CFG["max_depth"],
            random_state=_CAT_CFG["random_state"],
            # ``class_weight='balanced'`` adjusts weights inversely
            # proportional to class frequencies, helping the model
            # pay more attention to minority classes.
            class_weight="balanced",
            n_jobs=-1,
        )

    elif model_type == "logistic_regression":
        return LogisticRegression(
            max_iter=1_000,
            random_state=_CAT_CFG["random_state"],
            class_weight="balanced",
            multi_class="multinomial",
            solver="lbfgs",
        )

    else:
        raise ValueError(
            f"Unknown model_type='{model_type}'.  "
            f"Choose from: 'xgboost', 'random_forest', 'logistic_regression'."
        )


# ══════════════════════════════════════════════════════════════
# ExpenseCategorizer  (ML Baseline)
# ══════════════════════════════════════════════════════════════
class ExpenseCategorizer:
    """Classify expenses into predefined categories using traditional ML.

    The pipeline is:

    1. Accept a pre-computed feature matrix (from ``FeatureEngineer``).
    2. Optionally apply **SMOTE** to oversample minority classes.
    3. Train an XGBoost / Random Forest / Logistic Regression model.
    4. Predict categories with associated confidence scores.

    Args:
        model_type: Backend classifier — ``'xgboost'`` (default),
            ``'random_forest'``, or ``'logistic_regression'``.

    Example:
        >>> cat = ExpenseCategorizer(model_type="random_forest")
        >>> cat.train(X_train, y_train)
        >>> label, conf = cat.predict(feature_vec)
    """

    def __init__(self, model_type: str = _CAT_CFG["model_type"]) -> None:
        self.model_type: str = model_type
        self.model = _build_classifier(model_type)
        self._is_fitted: bool = False

        # Map label ↔ index for consistent encoding
        self._label_to_idx: Dict[str, int] = {
            cat: i for i, cat in enumerate(_CATEGORIES)
        }
        self._idx_to_label: Dict[int, str] = {
            i: cat for i, cat in enumerate(_CATEGORIES)
        }

        logger.info(
            "ExpenseCategorizer initialised  (backend=%s, categories=%d)",
            model_type,
            len(_CATEGORIES),
        )

    # ─────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────
    def train(
        self,
        X: np.ndarray,
        y: Union[np.ndarray, Sequence[str]],
        use_smote: bool = _CAT_CFG["use_smote"],
        cv_folds: int = _CAT_CFG["cv_folds"],
    ) -> Dict[str, Any]:
        """Train the classifier with optional SMOTE and cross-validation.

        Args:
            X: Feature matrix of shape ``(n_samples, n_features)``.
            y: Target labels — either integer indices or category strings.
            use_smote: If ``True``, apply SMOTE to handle class imbalance.
                SMOTE (Synthetic Minority Over-sampling Technique) generates
                synthetic samples for minority classes by interpolating
                between existing minority-class neighbours.
            cv_folds: Number of cross-validation folds.

        Returns:
            Dict with ``'cv_scores'`` (per-fold accuracy) and
            ``'cv_mean'`` (mean accuracy).
        """
        # ── Encode string labels to integers if needed ───────
        y_encoded = self._encode_labels(y)

        # ── Optional SMOTE ───────────────────────────────────
        X_train, y_train = X, y_encoded
        if use_smote:
            try:
                from imblearn.over_sampling import SMOTE

                # SMOTE needs at least k_neighbors + 1 samples per class.
                # We set k_neighbors = min(5, smallest_class_count - 1).
                unique, counts = np.unique(y_train, return_counts=True)
                min_count = counts.min()
                k = max(1, min(5, int(min_count) - 1))

                if min_count < 2:
                    logger.warning(
                        "Too few samples in minority class (%d) to apply "
                        "SMOTE; skipping oversampling.",
                        min_count,
                    )
                else:
                    smote = SMOTE(k_neighbors=k, random_state=_CAT_CFG["random_state"])
                    X_train, y_train = smote.fit_resample(X, y_encoded)
                    logger.info(
                        "SMOTE applied  (before=%d, after=%d)",
                        len(y_encoded),
                        len(y_train),
                    )
            except ImportError:
                logger.warning(
                    "imbalanced-learn not installed — SMOTE disabled.  "
                    "Install with:  pip install imbalanced-learn"
                )

        # ── Cross-validation ─────────────────────────────────
        cv_scores: np.ndarray = np.array([])
        try:
            cv_scores = cross_val_score(
                _build_classifier(self.model_type),
                X_train,
                y_train,
                cv=min(cv_folds, len(np.unique(y_train))),
                scoring="accuracy",
            )
            logger.info(
                "Cross-validation accuracy: %.4f ± %.4f",
                cv_scores.mean(),
                cv_scores.std(),
            )
        except Exception as exc:
            logger.warning("Cross-validation failed: %s", exc)

        # ── Fit final model on full (possibly SMOTE'd) data ──
        self.model.fit(X_train, y_train)
        self._is_fitted = True
        logger.info("Model trained on %d samples.", len(y_train))

        return {
            "cv_scores": cv_scores.tolist() if len(cv_scores) else [],
            "cv_mean": float(cv_scores.mean()) if len(cv_scores) else 0.0,
        }

    # ─────────────────────────────────────────────────────────
    # Prediction (single)
    # ─────────────────────────────────────────────────────────
    def predict(
        self,
        features: np.ndarray,
    ) -> Tuple[str, float]:
        """Predict the expense category for a single feature vector.

        Args:
            features: 1-D numpy array (one sample).

        Returns:
            ``(category_string, confidence_score)`` where confidence is
            the maximum predicted class probability.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        self._check_fitted()

        # Ensure 2-D for sklearn: shape (1, n_features)
        X = features.reshape(1, -1)

        # Predicted class index
        pred_idx: int = int(self.model.predict(X)[0])
        category: str = self._idx_to_label.get(pred_idx, "OTHER")

        # Confidence = max class probability
        confidence: float = 0.0
        if hasattr(self.model, "predict_proba"):
            probas = self.model.predict_proba(X)[0]
            confidence = float(probas.max())

        return category, confidence

    # ─────────────────────────────────────────────────────────
    # Prediction (batch)
    # ─────────────────────────────────────────────────────────
    def predict_batch(
        self,
        feature_matrix: np.ndarray,
    ) -> List[Tuple[str, float]]:
        """Predict categories for multiple feature vectors at once.

        Args:
            feature_matrix: 2-D numpy array ``(n_samples, n_features)``.

        Returns:
            List of ``(category, confidence)`` tuples.
        """
        self._check_fitted()

        pred_indices = self.model.predict(feature_matrix)
        confidences: np.ndarray = np.zeros(len(pred_indices))

        if hasattr(self.model, "predict_proba"):
            probas = self.model.predict_proba(feature_matrix)
            confidences = probas.max(axis=1)

        results: List[Tuple[str, float]] = []
        for idx, conf in zip(pred_indices, confidences):
            cat = self._idx_to_label.get(int(idx), "OTHER")
            results.append((cat, float(conf)))

        return results

    # ─────────────────────────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────────────────────────
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: Union[np.ndarray, Sequence[str]],
    ) -> Dict[str, Any]:
        """Evaluate the model and print a classification report.

        Args:
            X_test: Test feature matrix.
            y_test: True labels (strings or int indices).

        Returns:
            Dict containing ``'classification_report'`` (str) and
            ``'confusion_matrix'`` (nested list).
        """
        self._check_fitted()

        y_true = self._encode_labels(y_test)
        y_pred = self.model.predict(X_test)

        # Build the report using category names as target labels
        present_indices = sorted(set(y_true) | set(y_pred))
        target_names = [self._idx_to_label.get(i, f"class_{i}") for i in present_indices]

        report: str = classification_report(
            y_true,
            y_pred,
            labels=present_indices,
            target_names=target_names,
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred, labels=present_indices)

        logger.info("Classification Report:\n%s", report)
        logger.info("Confusion Matrix:\n%s", cm)

        return {
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }

    # ─────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────
    def save_model(self, path: Optional[Union[str, Path]] = None) -> None:
        """Serialise the trained model to disk with joblib.

        Args:
            path: Destination path.  Defaults to
                ``models/categorizer/<model_type>_categorizer.joblib``.
        """
        self._check_fitted()

        if path is None:
            save_dir = Path(_CAT_CFG["model_save_dir"])
            save_dir.mkdir(parents=True, exist_ok=True)
            path = save_dir / f"{self.model_type}_categorizer.joblib"
        else:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {"model": self.model, "model_type": self.model_type},
            path,
        )
        logger.info("Model saved → %s", path)

    def load_model(self, path: Optional[Union[str, Path]] = None) -> None:
        """Load a previously saved model from disk.

        Args:
            path: Source path.  Defaults to
                ``models/categorizer/<model_type>_categorizer.joblib``.
        """
        if path is None:
            path = Path(_CAT_CFG["model_save_dir"]) / f"{self.model_type}_categorizer.joblib"
        else:
            path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        data = joblib.load(path)
        self.model = data["model"]
        self.model_type = data["model_type"]
        self._is_fitted = True
        logger.info("Model loaded ← %s  (type=%s)", path, self.model_type)

    # ─────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────
    def _encode_labels(
        self,
        y: Union[np.ndarray, Sequence[str]],
    ) -> np.ndarray:
        """Convert string labels to int indices (no-op if already ints)."""
        arr = np.asarray(y)
        if arr.dtype.kind in ("U", "S", "O"):
            # String array → map through label dict
            encoded = np.array(
                [self._label_to_idx.get(str(lbl), len(_CATEGORIES) - 1) for lbl in arr],
                dtype=np.int64,
            )
            return encoded
        return arr.astype(np.int64)

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "Model has not been trained yet.  Call ``train()`` or "
                "``load_model()`` first."
            )

    def __repr__(self) -> str:
        return (
            f"ExpenseCategorizer(model_type='{self.model_type}', "
            f"fitted={self._is_fitted})"
        )


# ══════════════════════════════════════════════════════════════
# BERTCategorizer  (DL / Transfer-Learning Approach)
# ══════════════════════════════════════════════════════════════
#
# This class is wrapped in a try/except block.  If the user has not
# installed ``transformers`` or ``torch``, the import will fail
# gracefully and the class will simply not be available.
# ══════════════════════════════════════════════════════════════

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        DistilBertForSequenceClassification,
        DistilBertTokenizerFast,
        get_linear_schedule_with_warmup,
    )

    # Flag: DL dependencies available
    _DL_AVAILABLE = True

except ImportError:
    _DL_AVAILABLE = False
    logger.info(
        "transformers / torch not installed — BERTCategorizer will "
        "not be available.  Install with:  "
        "pip install transformers torch"
    )


if _DL_AVAILABLE:

    # ── PyTorch Dataset ──────────────────────────────────────
    class _ExpenseTextDataset(Dataset):  # type: ignore[type-arg]
        """Simple text + label dataset for fine-tuning DistilBERT.

        Each item is tokenised on-the-fly by the DistilBERT tokeniser
        so that max-length / padding is handled automatically.
        """

        def __init__(
            self,
            texts: List[str],
            labels: List[int],
            tokenizer: "DistilBertTokenizerFast",
            max_length: int = _CAT_CFG["bert_max_length"],
        ) -> None:
            self.texts = texts
            self.labels = labels
            self.tokenizer = tokenizer
            self.max_length = max_length

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> Dict[str, "torch.Tensor"]:
            encoding = self.tokenizer(
                self.texts[idx],
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return {
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
                "label": torch.tensor(self.labels[idx], dtype=torch.long),
            }

    # ── BERTCategorizer ──────────────────────────────────────
    class BERTCategorizer:
        """Fine-tune DistilBERT for expense-description classification.

        ┌─────────────────────────────────────────────────────────┐
        │  TRANSFER-LEARNING WALKTHROUGH                          │
        │                                                         │
        │  1. We load DistilBERT *pre-trained* weights from       │
        │     HuggingFace.  These weights encode general English  │
        │     language understanding.                             │
        │                                                         │
        │  2. We add a classification head (linear layer) on top  │
        │     that maps the [CLS] token embedding to our 10       │
        │     expense categories.                                 │
        │                                                         │
        │  3. During fine-tuning:                                  │
        │     • The classification head learns *from scratch*.    │
        │     • The DistilBERT body is updated with a *very small*│
        │       learning rate (2e-5), gently adjusting pre-trained│
        │       representations to our domain.                    │
        │                                                         │
        │  4. Because the body already understands syntax,         │
        │     semantics, and word relationships, we need far      │
        │     fewer labelled examples than training from scratch.  │
        └─────────────────────────────────────────────────────────┘

        Args:
            model_name: HuggingFace model identifier, e.g.
                ``'distilbert-base-uncased'``.
            num_labels: Number of target classes.
            device: ``'cuda'`` or ``'cpu'``.  Auto-detected if ``None``.

        Example:
            >>> bc = BERTCategorizer()
            >>> bc.train(train_texts, train_labels, epochs=3)
            >>> category, confidence = bc.predict("Uber ride to airport")
        """

        def __init__(
            self,
            model_name: str = _CAT_CFG["bert_model_name"],
            num_labels: int = len(_CATEGORIES),
            device: Optional[str] = None,
        ) -> None:
            self.model_name = model_name
            self.num_labels = num_labels

            # Device selection
            if device:
                self.device = torch.device(device)
            else:
                self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )

            # ── TRANSFER LEARNING: Load pre-trained DistilBERT ──
            # ``from_pretrained`` downloads the weights that were
            # trained on a massive English corpus.  We are
            # *transferring* that knowledge to our expense domain.
            self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
            self.model = DistilBertForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_labels,
            ).to(self.device)

            self._is_fitted: bool = False

            # Label maps
            self._label_to_idx: Dict[str, int] = {
                cat: i for i, cat in enumerate(_CATEGORIES)
            }
            self._idx_to_label: Dict[int, str] = {
                i: cat for i, cat in enumerate(_CATEGORIES)
            }

            logger.info(
                "BERTCategorizer initialised  (model=%s, device=%s)",
                model_name,
                self.device,
            )

        # ── Training ─────────────────────────────────────────
        def train(
            self,
            texts: List[str],
            labels: Union[List[str], List[int]],
            epochs: int = _CAT_CFG["bert_epochs"],
            batch_size: int = _CAT_CFG["bert_batch_size"],
            learning_rate: float = _CAT_CFG["bert_learning_rate"],
        ) -> Dict[str, List[float]]:
            """Fine-tune DistilBERT on expense descriptions.

            Args:
                texts: Raw description strings.
                labels: Category strings or int indices.
                epochs: Number of training epochs.
                batch_size: Mini-batch size.
                learning_rate: Peak LR for the linear schedule.

            Returns:
                Dict with ``'epoch_losses'`` list.
            """
            # Encode string labels
            int_labels: List[int] = []
            for lbl in labels:
                if isinstance(lbl, str):
                    int_labels.append(
                        self._label_to_idx.get(lbl, len(_CATEGORIES) - 1)
                    )
                else:
                    int_labels.append(int(lbl))

            dataset = _ExpenseTextDataset(
                texts, int_labels, self.tokenizer
            )
            loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=True
            )

            # ── Optimiser & scheduler ────────────────────────
            # TRANSFER-LEARNING DETAIL: We use a *very small* LR
            # (2e-5) so the pre-trained weights are nudged gently,
            # not destroyed.  A linear warm-up schedule helps
            # stabilise training in the first few steps.
            optimiser = torch.optim.AdamW(
                self.model.parameters(), lr=learning_rate, weight_decay=0.01
            )
            total_steps = len(loader) * epochs
            scheduler = get_linear_schedule_with_warmup(
                optimiser,
                num_warmup_steps=int(0.1 * total_steps),
                num_training_steps=total_steps,
            )

            self.model.train()
            epoch_losses: List[float] = []

            for epoch in range(epochs):
                running_loss: float = 0.0
                for batch in loader:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    batch_labels = batch["label"].to(self.device)

                    optimiser.zero_grad()
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=batch_labels,
                    )
                    loss = outputs.loss
                    loss.backward()
                    # Gradient clipping prevents exploding gradients,
                    # which is important when fine-tuning deep models.
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=1.0
                    )
                    optimiser.step()
                    scheduler.step()

                    running_loss += loss.item()

                avg_loss = running_loss / max(len(loader), 1)
                epoch_losses.append(avg_loss)
                logger.info(
                    "Epoch %d/%d — loss: %.4f", epoch + 1, epochs, avg_loss
                )

            self._is_fitted = True
            logger.info("DistilBERT fine-tuning complete.")
            return {"epoch_losses": epoch_losses}

        # ── Prediction (single) ──────────────────────────────
        def predict(self, text: str) -> Tuple[str, float]:
            """Predict expense category for a single description.

            Args:
                text: Raw expense description string.

            Returns:
                ``(category_string, confidence)`` — confidence is the
                softmax probability of the winning class.
            """
            if not self._is_fitted:
                raise RuntimeError(
                    "BERTCategorizer has not been trained yet.  "
                    "Call ``train()`` or ``load_model()`` first."
                )

            self.model.eval()
            encoding = self.tokenizer(
                text,
                max_length=_CAT_CFG["bert_max_length"],
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                logits = outputs.logits
                probas = torch.softmax(logits, dim=-1).cpu().numpy()[0]

            pred_idx = int(probas.argmax())
            category = self._idx_to_label.get(pred_idx, "OTHER")
            confidence = float(probas[pred_idx])

            return category, confidence

        # ── Persistence ──────────────────────────────────────
        def save_model(self, path: Optional[Union[str, Path]] = None) -> None:
            """Save fine-tuned model + tokeniser to a directory.

            Args:
                path: Target directory.  Defaults to config value.
            """
            save_dir = Path(path) if path else Path(_CAT_CFG["bert_model_save_dir"])
            save_dir.mkdir(parents=True, exist_ok=True)

            self.model.save_pretrained(str(save_dir))
            self.tokenizer.save_pretrained(str(save_dir))
            logger.info("BERTCategorizer saved → %s", save_dir)

        def load_model(self, path: Optional[Union[str, Path]] = None) -> None:
            """Load a previously fine-tuned model + tokeniser.

            Args:
                path: Source directory.  Defaults to config value.

            This is ALSO transfer learning in action: we load weights
            that were *already* fine-tuned on our expense data (which
            themselves started from pre-trained DistilBERT weights).
            """
            load_dir = Path(path) if path else Path(_CAT_CFG["bert_model_save_dir"])
            if not load_dir.exists():
                raise FileNotFoundError(
                    f"BERT model directory not found: {load_dir}"
                )

            self.tokenizer = DistilBertTokenizerFast.from_pretrained(str(load_dir))
            self.model = DistilBertForSequenceClassification.from_pretrained(
                str(load_dir)
            ).to(self.device)
            self._is_fitted = True
            logger.info("BERTCategorizer loaded ← %s", load_dir)

        def __repr__(self) -> str:
            return (
                f"BERTCategorizer(model='{self.model_name}', "
                f"device={self.device}, fitted={self._is_fitted})"
            )

else:
    # If DL libraries are missing, define a placeholder so that
    # ``from src.expense_analysis.categorizer import BERTCategorizer``
    # doesn't crash — it will simply be ``None``.
    class BERTCategorizer:  # type: ignore[no-redef]
        """Placeholder — ``transformers`` / ``torch`` not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "BERTCategorizer requires 'transformers' and 'torch'.  "
                "Install them with:  pip install transformers torch"
            )
