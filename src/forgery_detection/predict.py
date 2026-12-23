"""DocuVerify (DocuGuard AI) — Forgery Detection Inference & Grad-CAM Module.

Stage 2 fixes applied:
  - Reads ``backbone``, ``num_classes``, ``image_size``, ``ela_quality``,
    ``ela_scale``, and ``normalize_jpeg_quality`` directly from checkpoint metadata.
  - Applies EXIF orientation normalization via ``load_oriented_rgb()``.
  - Returns explicit ``probabilities`` (``authentic`` & ``tampered``) and
    ``forgery_probability`` = ``P(tampered)`` alongside ``confidence``.
  - Properly manages ``GradCAM`` hook cleanup via ``close()``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.configs import CONFIG
from src.forgery_detection.ela import (
    generate_ela_from_pil,
    load_oriented_rgb,
    normalize_to_jpeg,
)
from src.forgery_detection.model import ForgeryDetector, GradCAM

logger = logging.getLogger(__name__)

_LABEL_NAMES: Dict[int, str] = {0: "authentic", 1: "tampered"}


class ForgeryPredictor:
    """High-level inference wrapper for a trained ``ForgeryDetector``."""

    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "auto",
        backbone: Optional[str] = None,
        num_classes: Optional[int] = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=False,
        )
        metadata: Dict[str, Any] = (
            checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
        )
        self.metadata: Dict[str, Any] = metadata

        resolved_backbone = backbone or metadata.get("backbone") or CONFIG["model"]["backbone"]
        resolved_classes = int(
            num_classes or metadata.get("num_classes") or CONFIG["model"]["num_classes"]
        )
        self.image_size = int(metadata.get("image_size") or CONFIG["dataset"]["image_size"])
        self.ela_quality = int(metadata.get("ela_quality") or CONFIG["ela"]["quality"])
        self.ela_scale = int(metadata.get("ela_scale") or CONFIG["ela"]["scale"])
        self.normalize_jpeg_quality: Optional[int] = metadata.get("normalize_jpeg_quality")

        self.model = ForgeryDetector(
            num_classes=resolved_classes,
            backbone=resolved_backbone,
            pretrained=False,
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(
                "Loaded checkpoint %s (epoch=%s, val_f1=%s, dataset=%s)",
                self.model_path.name,
                checkpoint.get("epoch", "?"),
                checkpoint.get("metrics", {}).get("f1", "?"),
                metadata.get("dataset", "unknown"),
            )
        else:
            self.model.load_state_dict(checkpoint)
            logger.info("Loaded raw state dict from %s", self.model_path)

        self.model.to(self.device)
        self.model.eval()

        # Ensure RGB layer4 accepts gradients when Grad-CAM is requested
        for param in self.model.rgb_backbone.layer4.parameters():
            param.requires_grad = True

        self._transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=CONFIG["imagenet_mean"],
                    std=CONFIG["imagenet_std"],
                ),
            ]
        )
        self._gradcam: Optional[GradCAM] = None

    def close(self) -> None:
        """Release registered Grad-CAM hooks."""
        if self._gradcam is not None:
            self._gradcam.remove()
            self._gradcam = None

    def _prepare_inputs(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        rgb_pil = load_oriented_rgb(image_path)
        if self.normalize_jpeg_quality is not None:
            rgb_pil = normalize_to_jpeg(rgb_pil, quality=int(self.normalize_jpeg_quality))

        original_np = np.array(rgb_pil)
        ela_np = generate_ela_from_pil(
            rgb_pil,
            quality=self.ela_quality,
            scale=self.ela_scale,
        )
        ela_pil = Image.fromarray(ela_np)

        rgb_tensor = self._transform(rgb_pil).unsqueeze(0).to(self.device)
        ela_tensor = self._transform(ela_pil).unsqueeze(0).to(self.device)
        return {"rgb": rgb_tensor, "ela": ela_tensor, "original_image": original_np}

    @staticmethod
    def _format_probs(probs: torch.Tensor) -> Dict[str, Any]:
        prob_auth = float(probs[0].item())
        prob_tamp = float(probs[1].item())
        pred_class = int(probs.argmax().item())
        pred_prob = float(probs[pred_class].item())
        return {
            "label": _LABEL_NAMES[pred_class],
            "probability": round(pred_prob, 4),
            "confidence": round(pred_prob, 4),
            "forgery_probability": round(prob_tamp, 4),
            "probabilities": {
                "authentic": round(prob_auth, 4),
                "tampered": round(prob_tamp, 4),
            },
        }

    @torch.no_grad()
    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        inputs = self._prepare_inputs(image_path)
        logits = self.model(inputs["rgb"], inputs["ela"])
        probs = torch.softmax(logits, dim=1).squeeze(0)
        result = self._format_probs(probs)
        result["model_metadata"] = self.metadata
        return result

    def predict_batch(self, image_paths: List[Union[str, Path]]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for path in image_paths:
            try:
                res = self.predict(path)
                res["filename"] = Path(path).name
                results.append(res)
            except Exception as exc:
                logger.error("Failed to predict '%s': %s", path, exc)
                results.append(
                    {
                        "filename": Path(path).name,
                        "label": "error",
                        "probability": 0.0,
                        "confidence": 0.0,
                        "forgery_probability": 0.0,
                        "error": str(exc),
                    }
                )
        return results

    def predict_with_explanation(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Run inference and return Grad-CAM overlay separately from ELA."""
        if self._gradcam is None:
            self._gradcam = GradCAM(
                model=self.model,
                target_layer=self.model.rgb_backbone.layer4,
            )

        inputs = self._prepare_inputs(image_path)
        logits = self.model(inputs["rgb"], inputs["ela"])
        probs = torch.softmax(logits, dim=1).squeeze(0)
        pred_class = int(probs.argmax().item())

        heatmap = self._gradcam.generate_heatmap(
            rgb=inputs["rgb"],
            ela=inputs["ela"],
            target_class=pred_class,
            original_image=inputs["original_image"],
        )

        result = self._format_probs(probs)
        result["heatmap"] = heatmap
        result["gradcam_target_layer"] = "rgb_backbone.layer4"
        result["model_metadata"] = self.metadata
        return result

    def save_heatmap(
        self,
        image_path: Union[str, Path],
        output_path: Union[str, Path],
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result = self.predict_with_explanation(image_path)
        Image.fromarray(result["heatmap"]).save(output_path)
        return output_path
