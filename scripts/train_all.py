"""
DocuGuard AI - Train All Models Script
========================================

Trains all three ML/DL models end-to-end:
1. Forgery Detection (CNN)
2. Expense Categorizer (XGBoost)
3. Anomaly Detector (Isolation Forest)

Usage:
    python scripts/train_all.py
    python scripts/train_all.py --module forgery    # Train only forgery
    python scripts/train_all.py --module expense    # Train only expense
    python scripts/train_all.py --module anomaly    # Train only anomaly
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, setup_logging, set_seed, MODELS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def train_forgery_detector(
    config: dict,
    dataset_type: str = "finditagain",
    data_dir_override: str | None = None,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    normalize_jpeg: int | None = None,
    pretrained: bool = True,
):
    """Train the dual-stream ResNet50 + ELA forgery detector."""
    logger.info("=" * 60)
    logger.info("Training Module 1: Forgery Detection (%s)", dataset_type)
    logger.info("=" * 60)

    import torch
    from src.forgery_detection.dataset import get_dataloaders
    from src.forgery_detection.model import ForgeryDetector
    from src.forgery_detection.train import Trainer

    fd_config = dict(config.get("forgery_detection", {}))
    default_dir = (
        "data/raw/FindItAgain"
        if dataset_type == "finditagain"
        else fd_config.get("data_dir", "data/raw/CASIA2")
    )
    data_dir = Path(data_dir_override) if data_dir_override else (PROJECT_ROOT / default_dir)

    if not data_dir.exists():
        logger.error(
            "Dataset not found at %s. See data/README.md for FindItAgain setup instructions.",
            data_dir,
        )
        return

    image_size = int(fd_config.get("image_size", 224))
    ela_quality = int(fd_config.get("ela_quality", 90))
    ela_scale = int(fd_config.get("ela_scale", 10))
    batch_size = int(batch_size_override or fd_config.get("batch_size", 16))
    epochs = int(epochs_override or fd_config.get("epochs", 30))
    seed = int(config.get("general", {}).get("random_seed", 42))

    train_loader, val_loader, test_loader = get_dataloaders(
        root_dir=str(data_dir),
        batch_size=batch_size,
        image_size=image_size,
        ela_quality=ela_quality,
        ela_scale=ela_scale,
        seed=seed,
        dataset_type=dataset_type,
        normalize_jpeg_quality=normalize_jpeg,
        manifest_path=MODELS_DIR / "split_manifest.json",
    )

    logger.info(
        "Dataset loaded: %d train, %d val, %d test",
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(test_loader.dataset),
    )

    train_labels = [lbl for _, lbl in train_loader.dataset.samples]
    c0 = max(train_labels.count(0), 1)
    c1 = max(train_labels.count(1), 1)
    total_c = c0 + c1
    class_weights = torch.tensor(
        [total_c / (2.0 * c0), total_c / (2.0 * c1)],
        dtype=torch.float32,
    )

    freeze_cfg = fd_config.get("freeze_backbone_layers", "layer2")
    model = ForgeryDetector(
        num_classes=int(fd_config.get("num_classes", 2)),
        backbone=fd_config.get("backbone", "resnet50"),
        pretrained=pretrained,
        freeze_up_to=freeze_cfg,
    )

    fd_config["num_epochs"] = epochs
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=fd_config,
        checkpoint_dir=MODELS_DIR,
        checkpoint_name=fd_config.get("best_model_name", "forgery_detector_best.pth"),
        model_metadata={
            "dataset": dataset_type,
            "data_dir": str(data_dir),
            "image_size": image_size,
            "ela_quality": ela_quality,
            "ela_scale": ela_scale,
            "normalize_jpeg_quality": normalize_jpeg,
        },
        class_weights=class_weights,
        seed=seed,
    )

    history = trainer.fit(num_epochs=epochs)
    trainer.plot_training_history(save_path=str(MODELS_DIR / "forgery_training.png"))

    from src.utils.visualization import plot_training_history
    plot_training_history(history.to_dict(), save_path=MODELS_DIR / "forgery_training_summary.png")

    if len(test_loader.dataset) > 0:
        test_metrics = trainer.evaluate_loader(test_loader)
        trainer.save_evaluation_report(
            test_metrics,
            cm_plot_path=PROJECT_ROOT / "outputs" / "confusion_matrix.png",
        )
        logger.info("Held-out test metrics: %s", {k: v for k, v in test_metrics.items() if k != "classification_report"})

    logger.info("Forgery detection model trained and saved to %s", trainer.checkpoint_path)


def train_expense_categorizer(config: dict):
    """
    Train the expense categorizer on Financial Transaction dataset.
    """
    logger.info("=" * 60)
    logger.info("Training Module 2: Expense Categorizer")
    logger.info("=" * 60)
    
    import pandas as pd
    import numpy as np
    from src.expense_analysis.categorizer import ExpenseCategorizer
    
    ec_config = config.get('expense_categorizer', {})
    data_dir = PROJECT_ROOT / "data" / "raw" / "financial"
    
    # Load data
    train_path = data_dir / "train.csv"
    if not train_path.exists():
        # Try alternative filenames
        csv_files = list(data_dir.glob("*.csv"))
        if csv_files:
            train_path = csv_files[0]
        else:
            logger.error(
                f"Training data not found at {data_dir}. "
                "Run 'python scripts/download_data.py' first."
            )
            return
    
    logger.info(f"Loading data from {train_path}")
    df = pd.read_csv(train_path)
    
    # Detect column names (different datasets may have different names)
    text_col = None
    label_col = None
    for col in df.columns:
        col_lower = col.lower()
        if 'description' in col_lower or 'narration' in col_lower or 'text' in col_lower:
            text_col = col
        if 'category' in col_lower or 'label' in col_lower or 'class' in col_lower:
            label_col = col
    
    if text_col is None or label_col is None:
        logger.error(f"Could not detect text/label columns. Columns: {list(df.columns)}")
        return
    
    logger.info(f"Using columns: text='{text_col}', label='{label_col}'")
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Categories: {df[label_col].nunique()}")
    
    # Train
    categorizer = ExpenseCategorizer(
        model_type=ec_config.get('model_type', 'xgboost'),
    )
    
    texts = df[text_col].fillna("").tolist()
    labels = df[label_col].tolist()
    
    categorizer.train(texts, labels)
    categorizer.save_model()
    
    logger.info("✅ Expense categorizer trained and saved!")


def train_anomaly_detector(config: dict):
    """
    Train the anomaly detector on synthetic/financial data.
    """
    logger.info("=" * 60)
    logger.info("Training Module 3: Anomaly Detector")
    logger.info("=" * 60)
    
    import numpy as np
    from src.expense_analysis.anomaly_detector import AnomalyDetector
    
    ad_config = config.get('anomaly_detector', {})
    
    # If we have real transaction data from the expense dataset, use it.
    # Otherwise, generate synthetic data for demonstration.
    data_dir = PROJECT_ROOT / "data" / "raw" / "financial"
    
    try:
        import pandas as pd
        csv_files = list(data_dir.glob("*.csv"))
        
        if csv_files:
            df = pd.read_csv(csv_files[0])
            # Try to find amount column
            amount_col = None
            for col in df.columns:
                if 'amount' in col.lower():
                    amount_col = col
                    break
            
            if amount_col:
                amounts = df[amount_col].dropna().values.reshape(-1, 1)
                logger.info(f"Using real data: {len(amounts)} transactions")
            else:
                raise ValueError("No amount column found")
        else:
            raise FileNotFoundError("No CSV files")
    
    except (FileNotFoundError, ValueError, ImportError):
        logger.info("Generating synthetic transaction data for training...")
        np.random.seed(42)
        n_samples = 1000
        
        amounts = np.concatenate([
            np.random.lognormal(3.5, 0.8, n_samples - 20),   # Normal: ~$30-150
            np.random.uniform(2000, 10000, 20),                # Anomalies: $2000-10000
        ]).reshape(-1, 1)
        
        logger.info(f"Generated {len(amounts)} synthetic transactions")
    
    # Train
    if_config = ad_config.get('isolation_forest', {})
    detector = AnomalyDetector(
        contamination=if_config.get('contamination', 0.05),
        n_estimators=if_config.get('n_estimators', 200),
        random_state=if_config.get('random_state', 42),
    )
    
    detector.fit(amounts, feature_names=["amount"])
    detector.save_model()
    
    logger.info("✅ Anomaly detector trained and saved!")


def main():
    parser = argparse.ArgumentParser(description="Train DocuVerify / DocuGuard AI models")
    parser.add_argument(
        "--module",
        choices=["forgery", "expense", "anomaly", "all"],
        default="all",
        help="Which module to train (default: all)",
    )
    parser.add_argument(
        "--dataset",
        choices=["finditagain", "casia", "folders"],
        default="finditagain",
        help="Forgery dataset format (primary: finditagain)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override dataset directory path",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument(
        "--normalize-jpeg",
        type=int,
        default=None,
        help="Optional JPEG pre-save quality (e.g. 95) to reduce format bias",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config()
    set_seed()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("DocuVerify - Model Training | module=%s | dataset=%s", args.module, args.dataset)

    if args.module in ["forgery", "all"]:
        train_forgery_detector(
            config,
            dataset_type=args.dataset,
            data_dir_override=args.data_dir,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            normalize_jpeg=args.normalize_jpeg,
            pretrained=not args.no_pretrained,
        )

    if args.module in ["expense", "all"]:
        train_expense_categorizer(config)

    if args.module in ["anomaly", "all"]:
        train_anomaly_detector(config)

    logger.info("=" * 60)
    logger.info("Training finished! Artifacts saved in models/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
