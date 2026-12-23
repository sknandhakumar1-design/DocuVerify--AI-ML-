"""DocuVerify (DocuGuard AI) — Forgery Detection Package.

Uses lazy imports so lightweight modules like Error Level Analysis
(``generate_ela``, ``save_ela``, ``batch_generate_ela``) can be used
without requiring optional dependencies (e.g. ``torchvision``, ``cv2``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.forgery_detection.dataset import CASIADataset, get_dataloaders
    from src.forgery_detection.ela import (
        batch_generate_ela,
        generate_ela,
        save_ela,
    )
    from src.forgery_detection.model import CustomCNN, ForgeryDetector, GradCAM
    from src.forgery_detection.predict import ForgeryPredictor
    from src.forgery_detection.train import Trainer

__all__ = [
    "generate_ela",
    "save_ela",
    "batch_generate_ela",
    "CASIADataset",
    "get_dataloaders",
    "CustomCNN",
    "ForgeryDetector",
    "GradCAM",
    "Trainer",
    "ForgeryPredictor",
]


def __getattr__(name: str):
    if name in ("generate_ela", "save_ela", "batch_generate_ela"):
        from src.forgery_detection import ela

        return getattr(ela, name)
    if name in ("CASIADataset", "get_dataloaders"):
        from src.forgery_detection import dataset

        return getattr(dataset, name)
    if name in ("CustomCNN", "ForgeryDetector", "GradCAM"):
        from src.forgery_detection import model

        return getattr(model, name)
    if name == "Trainer":
        from src.forgery_detection.train import Trainer

        return Trainer
    if name == "ForgeryPredictor":
        from src.forgery_detection.predict import ForgeryPredictor

        return ForgeryPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
