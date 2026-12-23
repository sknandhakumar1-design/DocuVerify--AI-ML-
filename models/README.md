# Model Weights

Model weights are NOT stored in Git (they're too large — typically 50-200MB each).

## Download Pre-trained Weights

After training, model weights will be saved here. If you want to skip training
and use pre-trained weights, download them from the GitHub Releases page:

```bash
# Example (update URL after you create a release):
# wget https://github.com/Sanidhyaasati/DocuGuard-AI/releases/download/v1.0/forgery_detector_best.pth
# wget https://github.com/Sanidhyaasati/DocuGuard-AI/releases/download/v1.0/expense_categorizer.joblib
# wget https://github.com/Sanidhyaasati/DocuGuard-AI/releases/download/v1.0/anomaly_detector.joblib
```

## Expected Files After Training

| File | Module | Size (approx) |
|------|--------|---------------|
| `forgery_detector_best.pth` | Forgery Detection (PyTorch) | ~100MB |
| `expense_categorizer.joblib` | Expense Categorizer (XGBoost) | ~5MB |
| `tfidf_vectorizer.joblib` | TF-IDF Vectorizer (sklearn) | ~2MB |
| `anomaly_detector.joblib` | Anomaly Detector (IsolationForest) | ~5MB |
| `anomaly_scaler.joblib` | RobustScaler (sklearn) | ~1KB |

## Training Your Own Models

See the notebooks in `notebooks/` or run:
```bash
python scripts/train_all.py
```
