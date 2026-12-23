"""
DocuGuard AI - Anomaly Detection Module
========================================

Detects unusual/suspicious transactions using machine learning.
In finance, anomaly detection is critical for catching fraud,
billing errors, and policy violations.

Two approaches are implemented:
1. Isolation Forest (Primary) — Fast, interpretable, no labeled data needed
2. Autoencoder (Advanced) — Deep learning for complex non-linear patterns

How Isolation Forest Works (Intuitive Explanation):
===================================================
Imagine you have a forest of random decision trees. Each tree tries
to "isolate" a data point by randomly picking features and split values.

- NORMAL data points are "deep" in the forest (hard to isolate — 
  they're similar to many other points, so many splits are needed)
- ANOMALOUS data points are "shallow" (easy to isolate —
  they're so different that just a few random splits separate them)

The anomaly score = average depth across all trees.
Shallow depth → high anomaly score → suspicious!

Why RobustScaler instead of StandardScaler?
===========================================
Financial data is often SKEWED (most transactions are small, 
a few are very large). StandardScaler uses mean and std which 
are sensitive to outliers. RobustScaler uses median and IQR 
(interquartile range), which are resistant to outliers. This 
prevents large transactions from distorting the scaling.

Usage:
    from src.expense_analysis.anomaly_detector import AnomalyDetector
    
    detector = AnomalyDetector()
    detector.fit(training_features)
    result = detector.predict(new_transaction_features)
    print(result['is_anomaly'], result['reasons'])
"""

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
)

logger = logging.getLogger(__name__)


# ============================================================
# Isolation Forest Anomaly Detector (Primary)
# ============================================================

class AnomalyDetector:
    """
    Anomaly detection for financial transactions using Isolation Forest.
    
    Isolation Forest is an UNSUPERVISED algorithm — it doesn't need
    labeled data (fraud/not-fraud). It learns what "normal" looks like
    and flags anything significantly different as anomalous.
    
    This is perfect for financial data because:
    - Fraud labels are rare and expensive to obtain
    - New types of fraud emerge constantly (supervised models miss these)
    - Isolation Forest is fast and scales well
    
    Args:
        model_type: Algorithm to use. Options: 'isolation_forest', 'hybrid'.
        contamination: Expected proportion of anomalies in the data (0.0-0.5).
                      0.05 means we expect ~5% of transactions to be anomalous.
        n_estimators: Number of trees in the Isolation Forest.
                     More trees = more stable predictions but slower.
        random_state: Seed for reproducibility.
    
    Example:
        >>> detector = AnomalyDetector(contamination=0.05)
        >>> # Train on historical (mostly normal) transactions
        >>> detector.fit(historical_features)
        >>> # Check a new transaction
        >>> result = detector.predict(np.array([[500.0, 3, 1, 0.8]]))
        >>> print(result)
        {'is_anomaly': True, 'anomaly_score': -0.15, 'reasons': ['Amount significantly above average']}
    """
    
    def __init__(
        self,
        model_type: str = "isolation_forest",
        contamination: float = 0.05,
        n_estimators: int = 200,
        random_state: int = 42,
    ):
        self.model_type = model_type
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        
        # Initialize the Isolation Forest model
        # -----------------------------------------------
        # Key parameters:
        #   n_estimators: Number of isolation trees (more = better but slower)
        #   contamination: Fraction of outliers expected
        #   max_samples: 'auto' uses min(256, n_samples) — works well in practice
        #   random_state: For reproducible results
        # -----------------------------------------------
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples='auto',
            random_state=random_state,
            n_jobs=-1,  # Use all CPU cores
        )
        
        # RobustScaler for financial data (see docstring for why)
        # Uses median and IQR instead of mean and std
        self.scaler = RobustScaler()
        
        # Feature statistics for anomaly explanation
        self._feature_stats: Optional[Dict[str, Any]] = None
        self._feature_names: Optional[List[str]] = None
        self._is_fitted = False
        
        logger.info(
            f"AnomalyDetector initialized: model={model_type}, "
            f"contamination={contamination}, n_estimators={n_estimators}"
        )
    
    def fit(
        self,
        X: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "AnomalyDetector":
        """
        Train the anomaly detector on historical transaction data.
        
        IMPORTANT: The training data should be mostly NORMAL transactions.
        A small fraction of anomalies is OK (controlled by contamination),
        but the majority should represent typical spending patterns.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features).
               Each row is a transaction with features like:
               [amount, frequency, day_of_week, category_encoded, ...]
            feature_names: Optional names for each feature column.
                          Used for generating human-readable anomaly explanations.
        
        Returns:
            self (for method chaining: detector.fit(X).predict(X_new))
        """
        logger.info(f"Fitting anomaly detector on {X.shape[0]} samples with {X.shape[1]} features")
        
        # Store feature names for explanations
        if feature_names is not None:
            self._feature_names = feature_names
        else:
            self._feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Step 1: Scale the data
        # -----------------------------------------------
        # RobustScaler: x_scaled = (x - median) / IQR
        # This makes features comparable regardless of their
        # original scale (e.g., amount in dollars vs. count of items)
        # -----------------------------------------------
        X_scaled = self.scaler.fit_transform(X)
        
        # Step 2: Compute feature statistics for explanations
        # We'll use these later to explain WHY something is anomalous
        self._feature_stats = {
            'mean': np.mean(X, axis=0),
            'std': np.std(X, axis=0),
            'median': np.median(X, axis=0),
            'q25': np.percentile(X, 25, axis=0),
            'q75': np.percentile(X, 75, axis=0),
            'min': np.min(X, axis=0),
            'max': np.max(X, axis=0),
        }
        
        # Step 3: Fit the Isolation Forest
        self.model.fit(X_scaled)
        self._is_fitted = True
        
        # Log summary
        predictions = self.model.predict(X_scaled)
        n_anomalies = np.sum(predictions == -1)
        logger.info(
            f"Training complete. Detected {n_anomalies}/{X.shape[0]} "
            f"anomalies ({100 * n_anomalies / X.shape[0]:.1f}%)"
        )
        
        return self
    
    def predict(
        self,
        X: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Predict whether transactions are anomalous.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features) or 
               (n_features,) for a single transaction.
        
        Returns:
            Dict with keys:
                - 'is_anomaly': bool (or list of bools for batch)
                - 'anomaly_score': float (higher = more anomalous)
                - 'reasons': list of human-readable explanations
        
        Example:
            >>> result = detector.predict(np.array([[1500.0, 1, 5, 0.2]]))
            >>> result['is_anomaly']
            True
            >>> result['reasons']
            ['Amount ($1500) is 3.2 std above the mean ($245)']
        """
        if not self._is_fitted:
            logger.warning(
                "Model not fitted yet. Returning default (not anomalous). "
                "Call detector.fit(X) first with training data."
            )
            return {
                'is_anomaly': False,
                'anomaly_score': 0.0,
                'reasons': ['Model not trained yet — no anomaly detection performed'],
            }
        
        # Handle single sample
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Scale using the SAME scaler that was fitted on training data
        X_scaled = self.scaler.transform(X)
        
        # Get predictions: 1 = normal, -1 = anomaly
        predictions = self.model.predict(X_scaled)
        
        # Get anomaly scores (more negative = more anomalous)
        # score_samples returns the anomaly score for each sample
        scores = self.model.score_samples(X_scaled)
        
        # For single sample, return a simple dict
        if X.shape[0] == 1:
            is_anomaly = bool(predictions[0] == -1)
            anomaly_score = float(scores[0])
            reasons = self._get_anomaly_reasons(X[0], anomaly_score) if is_anomaly else []
            
            return {
                'is_anomaly': is_anomaly,
                'anomaly_score': anomaly_score,
                'reasons': reasons,
            }
        
        # For batch, return lists
        results = []
        for i in range(X.shape[0]):
            is_anomaly = bool(predictions[i] == -1)
            anomaly_score = float(scores[i])
            reasons = self._get_anomaly_reasons(X[i], anomaly_score) if is_anomaly else []
            
            results.append({
                'is_anomaly': is_anomaly,
                'anomaly_score': anomaly_score,
                'reasons': reasons,
            })
        
        return results
    
    def predict_batch(
        self,
        X: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Predict anomalies for a batch of transactions.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features).
        
        Returns:
            List of prediction dicts, one per sample.
        """
        result = self.predict(X)
        
        # If single result was returned, wrap it in a list
        if isinstance(result, dict):
            return [result]
        return result
    
    def _get_anomaly_reasons(
        self,
        features: np.ndarray,
        anomaly_score: float,
    ) -> List[str]:
        """
        Generate human-readable explanations for WHY a transaction is anomalous.
        
        This is CRITICAL for financial applications — you can't just say
        "this is suspicious" without explaining why. Auditors and users
        need actionable reasons.
        
        The approach: compare each feature value against the training
        distribution and flag features that deviate significantly.
        
        Args:
            features: Feature values for the anomalous transaction.
            anomaly_score: The model's anomaly score.
        
        Returns:
            List of human-readable reason strings.
        """
        reasons = []
        
        if self._feature_stats is None or self._feature_names is None:
            reasons.append(f"Anomaly detected (score: {anomaly_score:.3f})")
            return reasons
        
        means = self._feature_stats['mean']
        stds = self._feature_stats['std']
        q25 = self._feature_stats['q25']
        q75 = self._feature_stats['q75']
        
        for i, (value, name) in enumerate(zip(features, self._feature_names)):
            # Skip features with zero variance
            if stds[i] == 0:
                continue
            
            # How many standard deviations from the mean?
            z_score = abs(value - means[i]) / stds[i]
            
            # Flag features that are more than 2 std deviations away
            if z_score > 2.0:
                direction = "above" if value > means[i] else "below"
                reasons.append(
                    f"{name}: {value:.2f} is {z_score:.1f} std {direction} "
                    f"the mean ({means[i]:.2f})"
                )
            
            # Also check if outside IQR (interquartile range)
            iqr = q75[i] - q25[i]
            if iqr > 0:
                if value > q75[i] + 1.5 * iqr:
                    reasons.append(
                        f"{name}: {value:.2f} is an outlier "
                        f"(above Q3 + 1.5×IQR = {q75[i] + 1.5 * iqr:.2f})"
                    )
                elif value < q25[i] - 1.5 * iqr:
                    reasons.append(
                        f"{name}: {value:.2f} is an outlier "
                        f"(below Q1 - 1.5×IQR = {q25[i] - 1.5 * iqr:.2f})"
                    )
        
        # If no specific reasons found, give a generic one
        if not reasons:
            reasons.append(
                f"Unusual combination of features detected "
                f"(anomaly score: {anomaly_score:.3f})"
            )
        
        return reasons
    
    def evaluate(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate the anomaly detector against ground truth labels.
        
        Note: In practice, labeled data is rare for anomaly detection.
        This method is useful when you DO have labels (e.g., from a
        fraud investigation) to measure model performance.
        
        Args:
            X: Feature matrix.
            y_true: Ground truth labels (0=normal, 1=anomaly).
        
        Returns:
            Dict with precision, recall, F1 scores.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        
        # Convert: IsolationForest uses 1=normal, -1=anomaly
        # We want: 0=normal, 1=anomaly
        y_pred = np.where(predictions == -1, 1, 0)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary', zero_division=0,
        )
        
        report = classification_report(
            y_true, y_pred,
            target_names=['Normal', 'Anomaly'],
            zero_division=0,
        )
        
        logger.info(f"\nAnomaly Detection Evaluation:\n{report}")
        
        return {
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
        }
    
    def save_model(self, path: Optional[str] = None) -> None:
        """
        Save the trained model, scaler, and feature stats to disk.
        
        Args:
            path: Directory to save model files. Defaults to 'models/'.
        """
        if not self._is_fitted:
            raise RuntimeError("Cannot save unfitted model. Call fit() first.")
        
        if path is None:
            from src.config import MODELS_DIR
            path = MODELS_DIR
        
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = path / "anomaly_detector.joblib"
        joblib.dump(self.model, model_path)
        
        # Save scaler
        scaler_path = path / "anomaly_scaler.joblib"
        joblib.dump(self.scaler, scaler_path)
        
        # Save feature stats and names
        stats_path = path / "anomaly_stats.joblib"
        joblib.dump({
            'feature_stats': self._feature_stats,
            'feature_names': self._feature_names,
        }, stats_path)
        
        logger.info(f"Anomaly detector saved to {path}")
    
    def load_model(self, path: Optional[str] = None) -> None:
        """
        Load a trained model from disk.
        
        Args:
            path: Directory containing saved model files.
        """
        if path is None:
            from src.config import MODELS_DIR
            path = MODELS_DIR
        
        path = Path(path)
        
        model_path = path / "anomaly_detector.joblib"
        scaler_path = path / "anomaly_scaler.joblib"
        stats_path = path / "anomaly_stats.joblib"
        
        if not model_path.exists():
            raise FileNotFoundError(
                f"No saved model found at {model_path}. "
                "Train the model first using detector.fit(X)."
            )
        
        self.model = joblib.load(model_path)
        
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        
        if stats_path.exists():
            stats_data = joblib.load(stats_path)
            self._feature_stats = stats_data.get('feature_stats')
            self._feature_names = stats_data.get('feature_names')
        
        self._is_fitted = True
        logger.info(f"Anomaly detector loaded from {path}")


# ============================================================
# Autoencoder-based Anomaly Detector (Advanced / Optional)
# ============================================================

class AutoencoderDetector:
    """
    Anomaly detection using a Dense Autoencoder (PyTorch).
    
    How Autoencoders Work for Anomaly Detection:
    =============================================
    An autoencoder is a neural network that learns to COMPRESS data 
    into a smaller representation (encoding) and then DECOMPRESS it
    back to the original (decoding).
    
    Architecture:
        Input(n) → 64 → 32 → 16 (bottleneck) → 32 → 64 → Output(n)
        |--- Encoder (compress) ---|--- Decoder (decompress) ---|
    
    Training: Feed NORMAL transactions through the autoencoder.
    It learns to reconstruct normal patterns accurately.
    
    Inference: Feed a new transaction through the trained autoencoder.
    - Normal transaction → low reconstruction error (it knows this pattern)
    - Anomalous transaction → HIGH reconstruction error (never seen this pattern)
    
    If reconstruction_error > threshold → ANOMALY!
    
    Args:
        input_dim: Number of input features.
        hidden_dims: List of hidden layer sizes for the encoder.
                    The decoder mirrors these in reverse.
                    Default: [64, 32, 16] creates:
                    Encoder: input → 64 → 32 → 16
                    Decoder: 16 → 32 → 64 → input
        learning_rate: Optimizer learning rate.
        threshold_percentile: Percentile of training reconstruction errors
                            to use as the anomaly threshold.
                            95 means: anything worse than 95% of training 
                            samples is flagged as anomalous.
    """
    
    def __init__(
        self,
        input_dim: int = 10,
        hidden_dims: Optional[List[int]] = None,
        learning_rate: float = 0.001,
        threshold_percentile: float = 95.0,
    ):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or [64, 32, 16]
        self.learning_rate = learning_rate
        self.threshold_percentile = threshold_percentile
        self.threshold: Optional[float] = None
        self.scaler = RobustScaler()
        self._is_fitted = False
        
        # Build the autoencoder
        self.model = self._build_model()
        
        logger.info(
            f"AutoencoderDetector initialized: "
            f"input_dim={input_dim}, hidden_dims={self.hidden_dims}"
        )
    
    def _build_model(self):
        """
        Build the autoencoder neural network.
        
        Returns:
            PyTorch nn.Sequential model.
        """
        import torch
        import torch.nn as nn
        
        layers = []
        
        # --- Encoder ---
        # Progressively compress: input → 64 → 32 → 16 (bottleneck)
        dims = [self.input_dim] + self.hidden_dims
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
            # BatchNorm helps training stability
            layers.append(nn.BatchNorm1d(dims[i + 1]))
        
        # --- Decoder ---
        # Progressively decompress: 16 → 32 → 64 → input
        decoder_dims = list(reversed(self.hidden_dims)) + [self.input_dim]
        for i in range(len(decoder_dims) - 1):
            layers.append(nn.Linear(decoder_dims[i], decoder_dims[i + 1]))
            if i < len(decoder_dims) - 2:
                layers.append(nn.ReLU())
                layers.append(nn.BatchNorm1d(decoder_dims[i + 1]))
            # No activation on the output layer — we want unbounded reconstruction
        
        model = nn.Sequential(*layers)
        return model
    
    def fit(
        self,
        X: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: bool = True,
    ) -> "AutoencoderDetector":
        """
        Train the autoencoder on NORMAL transaction data.
        
        The autoencoder learns to reconstruct normal patterns.
        After training, we set a threshold based on reconstruction
        errors of the training data.
        
        Args:
            X: Feature matrix of NORMAL transactions (n_samples, n_features).
            epochs: Number of training passes through the data.
            batch_size: Number of samples per gradient update.
            verbose: Print training progress.
        
        Returns:
            self
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X_scaled)
        dataset = TensorDataset(X_tensor, X_tensor)  # input = target (autoencoder)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Loss and optimizer
        # MSE Loss measures how well the autoencoder reconstructs the input
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0
            
            for batch_input, batch_target in dataloader:
                # Forward pass: reconstruct the input
                reconstructed = self.model(batch_input)
                loss = criterion(reconstructed, batch_target)
                
                # Backward pass: update weights
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                n_batches += 1
            
            avg_loss = total_loss / n_batches
            
            if verbose and (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch + 1}/{epochs}] - Loss: {avg_loss:.6f}")
        
        # Set anomaly threshold
        # --------------------------------------------------
        # After training, compute reconstruction error for all training samples.
        # The threshold is set at the 95th percentile:
        # "If a new sample has higher reconstruction error than 95% of 
        #  training samples, it's probably anomalous."
        # --------------------------------------------------
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).numpy()
        
        self.threshold = float(np.percentile(errors, self.threshold_percentile))
        self._is_fitted = True
        
        logger.info(
            f"Autoencoder training complete. "
            f"Threshold (p{self.threshold_percentile:.0f}): {self.threshold:.6f}"
        )
        
        return self
    
    def predict(
        self,
        X: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Predict anomalies based on reconstruction error.
        
        Args:
            X: Feature matrix (n_samples, n_features) or (n_features,).
        
        Returns:
            Dict with 'is_anomaly', 'anomaly_score' (reconstruction error),
            and 'reasons'.
        """
        import torch
        
        if not self._is_fitted:
            return {
                'is_anomaly': False,
                'anomaly_score': 0.0,
                'reasons': ['Autoencoder not trained'],
            }
        
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).numpy()
        
        if X.shape[0] == 1:
            error = float(errors[0])
            is_anomaly = error > self.threshold
            reasons = []
            if is_anomaly:
                reasons.append(
                    f"Reconstruction error ({error:.4f}) exceeds threshold "
                    f"({self.threshold:.4f}) — pattern not seen during training"
                )
            return {
                'is_anomaly': is_anomaly,
                'anomaly_score': error,
                'reasons': reasons,
            }
        
        results = []
        for i, error in enumerate(errors):
            error = float(error)
            is_anomaly = error > self.threshold
            reasons = []
            if is_anomaly:
                reasons.append(
                    f"Reconstruction error ({error:.4f}) exceeds threshold "
                    f"({self.threshold:.4f})"
                )
            results.append({
                'is_anomaly': is_anomaly,
                'anomaly_score': error,
                'reasons': reasons,
            })
        
        return results
    
    def get_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """
        Get raw reconstruction errors for analysis/visualization.
        
        Args:
            X: Feature matrix.
        
        Returns:
            Array of reconstruction errors, one per sample.
        """
        import torch
        
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X_tensor)
            errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).numpy()
        
        return errors


# ============================================================
# Hybrid Detector (Combines Isolation Forest + Autoencoder)
# ============================================================

class HybridDetector:
    """
    Hybrid anomaly detection combining Isolation Forest and Autoencoder.
    
    Strategy:
    1. Train autoencoder on the data
    2. Use autoencoder's reconstruction error as an ADDITIONAL FEATURE
    3. Feed original features + reconstruction error into Isolation Forest
    
    This captures both:
    - Linear anomalies (Isolation Forest is good at these)
    - Non-linear/complex anomalies (Autoencoder catches these)
    
    Args:
        input_dim: Number of input features.
        contamination: Expected anomaly fraction.
    """
    
    def __init__(
        self,
        input_dim: int = 10,
        contamination: float = 0.05,
    ):
        self.ae_detector = AutoencoderDetector(input_dim=input_dim)
        self.if_detector = AnomalyDetector(contamination=contamination)
        self._is_fitted = False
        
        logger.info("HybridDetector initialized (Autoencoder + Isolation Forest)")
    
    def fit(
        self,
        X: np.ndarray,
        feature_names: Optional[List[str]] = None,
        ae_epochs: int = 50,
    ) -> "HybridDetector":
        """
        Train both models and combine features.
        
        Args:
            X: Feature matrix of normal transactions.
            feature_names: Names of input features.
            ae_epochs: Training epochs for the autoencoder.
        
        Returns:
            self
        """
        # Step 1: Train autoencoder
        self.ae_detector.fit(X, epochs=ae_epochs, verbose=False)
        
        # Step 2: Get reconstruction errors as new features
        recon_errors = self.ae_detector.get_reconstruction_error(X)
        
        # Step 3: Augment original features with reconstruction error
        X_augmented = np.column_stack([X, recon_errors])
        
        # Update feature names
        aug_feature_names = (feature_names or [f"f{i}" for i in range(X.shape[1])]) + ["recon_error"]
        
        # Step 4: Train Isolation Forest on augmented features
        self.if_detector.fit(X_augmented, feature_names=aug_feature_names)
        
        self._is_fitted = True
        logger.info("HybridDetector training complete")
        
        return self
    
    def predict(self, X: np.ndarray) -> Dict[str, Any]:
        """Predict using the hybrid approach."""
        if not self._is_fitted:
            return {
                'is_anomaly': False,
                'anomaly_score': 0.0,
                'reasons': ['Hybrid detector not trained'],
            }
        
        recon_errors = self.ae_detector.get_reconstruction_error(X)
        
        if X.ndim == 1:
            X_augmented = np.append(X, recon_errors)
        else:
            X_augmented = np.column_stack([X, recon_errors])
        
        return self.if_detector.predict(X_augmented)
