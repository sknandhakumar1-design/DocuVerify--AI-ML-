"""DocuVerify (DocuGuard AI) — Reproducible Forgery Detection Training Pipeline.

Stage 2 fixes applied:
  - Uses PyTorch 2.x ``torch.amp.autocast`` and ``torch.amp.GradScaler``
    (fixes crash with deprecated ``torch.cuda.amp.autocast(device_type=...)``).
  - Accepts both ``epochs`` (YAML config) and ``num_epochs`` (dict config).
  - Saves checkpoint to ``models/forgery_detector_best.pth`` (matching config & API).
  - Full RNG seeding (Python, NumPy, PyTorch CPU & CUDA).
  - Optional class-weighted ``CrossEntropyLoss`` for imbalanced datasets.
  - Differential learning rates (backbone fine-tune LR vs. ELA/fusion head LR).
  - Stores full architecture + preprocessing metadata inside every checkpoint.
  - ``evaluate()`` computes precision, recall, F1, AUC-ROC, accuracy, full
    classification report, and confusion matrix, exporting
    ``models/evaluation_report.json`` and ``outputs/confusion_matrix.png``.
"""

from __future__ import annotations

import copy
import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.configs import CONFIG

logger = logging.getLogger(__name__)


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class _History:
    """Accumulates per-epoch training and validation metrics."""

    def __init__(self) -> None:
        self.train_loss: List[float] = []
        self.train_acc: List[float] = []
        self.val_loss: List[float] = []
        self.val_acc: List[float] = []
        self.val_f1: List[float] = []
        self.val_precision: List[float] = []
        self.val_recall: List[float] = []
        self.val_auc: List[float] = []
        self.lr: List[float] = []

    def to_dict(self) -> Dict[str, List[float]]:
        return {k: list(v) for k, v in self.__dict__.items()}


def plot_confusion_matrix_png(
    cm: np.ndarray,
    labels: List[str],
    save_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    """Save a clean matplotlib confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


class Trainer:
    """End-to-end training & evaluation loop for ``ForgeryDetector``."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Optional[Dict[str, Any]] = None,
        checkpoint_dir: Optional[Path] = None,
        checkpoint_name: str = "forgery_detector_best.pth",
        model_metadata: Optional[Dict[str, Any]] = None,
        class_weights: Optional[torch.Tensor] = None,
        seed: int = 42,
    ) -> None:
        self.config: Dict[str, Any] = dict(config or CONFIG["training"])
        self.seed = seed
        seed_everything(seed)

        self.num_epochs = int(
            self.config.get("num_epochs") or self.config.get("epochs") or 30
        )
        self.patience = int(
            self.config.get("patience")
            or self.config.get("early_stopping_patience")
            or 7
        )
        self.lr = float(self.config.get("learning_rate", 1e-4))
        self.weight_decay = float(self.config.get("weight_decay", 1e-4))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Training device: %s", self.device)

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model_metadata = dict(model_metadata or {})

        if class_weights is not None:
            self.criterion: nn.Module = nn.CrossEntropyLoss(
                weight=class_weights.to(self.device)
            )
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Differential LR: slightly lower LR for pretrained backbone layers
        backbone_params = []
        head_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("rgb_backbone"):
                backbone_params.append(param)
            else:
                head_params.append(param)

        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": self.lr * 0.5})
        if head_params:
            param_groups.append({"params": head_params, "lr": self.lr})
        if not param_groups:
            raise ValueError("Model has no trainable parameters.")

        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(self.num_epochs, 1),
            eta_min=1e-7,
        )

        # PyTorch 2.x unified AMP API
        self.use_amp = bool(
            self.config.get("use_amp", True) and self.device.type == "cuda"
        )
        self.scaler: Optional[torch.amp.GradScaler] = (
            torch.amp.GradScaler("cuda") if self.use_amp else None
        )

        self._best_val_f1: float = -1.0
        self._best_epoch: int = 0
        self._epochs_without_improvement: int = 0
        self._best_model_state: Optional[Dict[str, Any]] = None
        self.history = _History()

        self.checkpoint_dir = Path(checkpoint_dir or CONFIG["models_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.checkpoint_dir / checkpoint_name

    def train_one_epoch(self) -> Tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch in self.train_loader:
            rgb = batch["rgb"].to(self.device, non_blocking=True)
            ela = batch["ela"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp and self.scaler is not None:
                with torch.amp.autocast(device_type="cuda"):
                    logits = self.model(rgb, ela)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(rgb, ela)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()

            running_loss += float(loss.item()) * rgb.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))

        return running_loss / max(total, 1), correct / max(total, 1)

    @torch.no_grad()
    def evaluate_loader(self, loader: DataLoader) -> Dict[str, Any]:
        """Compute full classification metrics and confusion matrix on *loader*."""
        self.model.eval()
        running_loss = 0.0
        all_labels: List[int] = []
        all_preds: List[int] = []
        all_probs: List[float] = []

        for batch in loader:
            rgb = batch["rgb"].to(self.device, non_blocking=True)
            ela = batch["ela"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            if self.use_amp:
                with torch.amp.autocast(device_type="cuda"):
                    logits = self.model(rgb, ela)
                    loss = self.criterion(logits, labels)
            else:
                logits = self.model(rgb, ela)
                loss = self.criterion(logits, labels)

            running_loss += float(loss.item()) * rgb.size(0)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

        total = max(len(all_labels), 1)
        cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
        try:
            auc_val = float(roc_auc_score(all_labels, all_probs))
        except ValueError:
            auc_val = 0.0

        return {
            "loss": round(running_loss / total, 6),
            "accuracy": round(float(accuracy_score(all_labels, all_preds)), 4),
            "precision": round(float(precision_score(all_labels, all_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(all_labels, all_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(all_labels, all_preds, zero_division=0)), 4),
            "auc": round(auc_val, 4),
            "samples": len(all_labels),
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(
                all_labels,
                all_preds,
                labels=[0, 1],
                target_names=["authentic", "tampered"],
                zero_division=0,
                output_dict=True,
            ),
        }

    def validate(self) -> Dict[str, Any]:
        return self.evaluate_loader(self.val_loader)

    def fit(self, num_epochs: Optional[int] = None) -> _History:
        epochs = int(num_epochs or self.num_epochs)
        logger.info("Starting training — %d epochs | device: %s | amp: %s", epochs, self.device, self.use_amp)
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            e_t0 = time.time()
            train_loss, train_acc = self.train_one_epoch()
            val_metrics = self.validate()
            self.scheduler.step()
            current_lr = float(self.optimizer.param_groups[-1]["lr"])

            self.history.train_loss.append(train_loss)
            self.history.train_acc.append(train_acc)
            self.history.val_loss.append(val_metrics["loss"])
            self.history.val_acc.append(val_metrics["accuracy"])
            self.history.val_f1.append(val_metrics["f1"])
            self.history.val_precision.append(val_metrics["precision"])
            self.history.val_recall.append(val_metrics["recall"])
            self.history.val_auc.append(val_metrics["auc"])
            self.history.lr.append(current_lr)

            logger.info(
                "Epoch %2d/%d | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f f1=%.4f auc=%.4f | lr=%.2e | %.1fs",
                epoch,
                epochs,
                train_loss,
                train_acc,
                val_metrics["loss"],
                val_metrics["accuracy"],
                val_metrics["f1"],
                val_metrics["auc"],
                current_lr,
                time.time() - e_t0,
            )

            if val_metrics["f1"] > self._best_val_f1:
                self._best_val_f1 = val_metrics["f1"]
                self._best_epoch = epoch
                self._epochs_without_improvement = 0
                self._best_model_state = copy.deepcopy(self.model.state_dict())
                self._save_checkpoint(epoch, val_metrics)
                logger.info("  -> New best model saved (val_f1=%.4f)", self._best_val_f1)
            else:
                self._epochs_without_improvement += 1

            if self._epochs_without_improvement >= self.patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", self.patience)
                break

        if self._best_model_state is not None:
            self.model.load_state_dict(self._best_model_state)

        self._save_history()
        logger.info("Training complete in %.1fs | best val_f1=%.4f (epoch %d)", time.time() - t0, self._best_val_f1, self._best_epoch)
        return self.history

    def save_evaluation_report(
        self,
        test_metrics: Dict[str, Any],
        report_path: Optional[Path] = None,
        cm_plot_path: Optional[Path] = None,
        synthetic_smoke_test: bool = False,
    ) -> Path:
        """Persist held-out test metrics + confusion matrix JSON and PNG."""
        out_json = Path(report_path or (self.checkpoint_dir / "evaluation_report.json"))
        payload = {
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint_path": str(self.checkpoint_path),
            "best_epoch": self._best_epoch,
            "seed": self.seed,
            "synthetic_smoke_test": synthetic_smoke_test,
            "metadata": self.model_metadata,
            "metrics": {
                k: v for k, v in test_metrics.items() if k != "classification_report"
            },
            "classification_report": test_metrics.get("classification_report", {}),
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if cm_plot_path is not None and "confusion_matrix" in test_metrics:
            plot_confusion_matrix_png(
                np.array(test_metrics["confusion_matrix"], dtype=int),
                labels=["authentic", "tampered"],
                save_path=Path(cm_plot_path),
                title="Forgery Detection — Test Confusion Matrix",
            )
        logger.info("Evaluation report saved -> %s", out_json)
        return out_json

    def _save_checkpoint(self, epoch: int, metrics: Dict[str, Any]) -> None:
        compact_metrics = {
            k: v
            for k, v in metrics.items()
            if isinstance(v, (int, float, str))
        }
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "metrics": compact_metrics,
                "config": self.config,
                "metadata": {
                    "backbone": getattr(self.model, "backbone_name", "resnet50"),
                    "num_classes": getattr(self.model, "num_classes", 2),
                    "image_size": self.model_metadata.get("image_size", CONFIG["dataset"]["image_size"]),
                    "ela_quality": self.model_metadata.get("ela_quality", CONFIG["ela"]["quality"]),
                    "ela_scale": self.model_metadata.get("ela_scale", CONFIG["ela"]["scale"]),
                    "normalize_jpeg_quality": self.model_metadata.get("normalize_jpeg_quality"),
                    "dataset": self.model_metadata.get("dataset", "unknown"),
                    "label_map": {"authentic": 0, "tampered": 1},
                    "seed": self.seed,
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                },
            },
            self.checkpoint_path,
        )

    def _save_history(self) -> None:
        history_path = self.checkpoint_dir / "training_history.json"
        history_path.write_text(json.dumps(self.history.to_dict(), indent=2), encoding="utf-8")

    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        if not self.history.train_loss:
            return
        epochs = range(1, len(self.history.train_loss) + 1)
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle("DocuVerify — Forgery Detection Training History", fontsize=14)

        axes[0, 0].plot(epochs, self.history.train_loss, label="Train Loss")
        axes[0, 0].plot(epochs, self.history.val_loss, label="Val Loss")
        axes[0, 0].set_title("Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(epochs, self.history.train_acc, label="Train Acc")
        axes[0, 1].plot(epochs, self.history.val_acc, label="Val Acc")
        axes[0, 1].set_title("Accuracy")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(epochs, self.history.val_f1, label="F1")
        axes[1, 0].plot(epochs, self.history.val_precision, "--", label="Precision")
        axes[1, 0].plot(epochs, self.history.val_recall, "--", label="Recall")
        axes[1, 0].set_title("Validation Metrics")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(epochs, self.history.lr)
        axes[1, 1].set_title("Learning Rate")
        axes[1, 1].set_yscale("log")
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        out = Path(save_path or (Path(CONFIG["outputs_dir"]) / "training_curves.png"))
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train DocuVerify ForgeryDetector")
    parser.add_argument("--dataset", choices=["finditagain", "casia", "folders"], default="finditagain")
    parser.add_argument("--data-dir", type=str, default="data/raw/FindItAgain")
    parser.add_argument("--epochs", type=int, default=CONFIG["training"]["num_epochs"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=CONFIG["dataset"]["image_size"])
    parser.add_argument("--ela-quality", type=int, default=CONFIG["ela"]["quality"])
    parser.add_argument("--ela-scale", type=int, default=CONFIG["ela"]["scale"])
    parser.add_argument("--normalize-jpeg", type=int, default=None, help="Optional JPEG pre-save quality (e.g. 95) to reduce format bias")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    from src.forgery_detection.dataset import get_dataloaders
    from src.forgery_detection.model import ForgeryDetector

    train_loader, val_loader, test_loader = get_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        ela_quality=args.ela_quality,
        ela_scale=args.ela_scale,
        seed=args.seed,
        dataset_type=args.dataset,
        normalize_jpeg_quality=args.normalize_jpeg,
        manifest_path=Path(CONFIG["models_dir"]) / "split_manifest.json",
    )

    # Compute inverse-frequency class weights for imbalanced datasets
    train_labels = [lbl for _, lbl in train_loader.dataset.samples]
    c0 = max(train_labels.count(0), 1)
    c1 = max(train_labels.count(1), 1)
    total_c = c0 + c1
    class_weights = torch.tensor([total_c / (2.0 * c0), total_c / (2.0 * c1)], dtype=torch.float32)

    model = ForgeryDetector(
        num_classes=2,
        backbone="resnet50",
        pretrained=True,
        dropout=CONFIG["model"]["dropout"],
        freeze_up_to=CONFIG["model"]["freeze_backbone_up_to"],
    )
    model.count_parameters()

    cfg = dict(CONFIG["training"])
    cfg["num_epochs"] = args.epochs
    meta = {
        "dataset": args.dataset,
        "data_dir": args.data_dir,
        "image_size": args.image_size,
        "ela_quality": args.ela_quality,
        "ela_scale": args.ela_scale,
        "normalize_jpeg_quality": args.normalize_jpeg,
    }
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        model_metadata=meta,
        class_weights=class_weights,
        seed=args.seed,
    )
    trainer.fit(num_epochs=args.epochs)
    trainer.plot_training_history()

    if len(test_loader.dataset) > 0:
        test_metrics = trainer.evaluate_loader(test_loader)
        trainer.save_evaluation_report(
            test_metrics,
            cm_plot_path=Path(CONFIG["outputs_dir"]) / "confusion_matrix.png",
        )
        logger.info("Test metrics: %s", {k: v for k, v in test_metrics.items() if k != "classification_report"})
