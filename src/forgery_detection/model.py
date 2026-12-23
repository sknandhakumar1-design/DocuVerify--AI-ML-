"""DocuVerify (DocuGuard AI) — Forgery Detection Model Architectures & Grad-CAM.

Preserves the exact existing architectures:
  1. ``CustomCNN``       — 4-block baseline CNN (no transfer learning).
  2. ``ForgeryDetector`` — Dual-stream ResNet50 (RGB) + lightweight CNN (ELA, 128-d)
                           -> concat (2176-d) -> FC(256) -> ReLU -> Dropout -> FC(num_classes).
  3. ``GradCAM``         — Gradient-weighted Class Activation Mapping.

Stage 2 fixes applied:
  - Fixed docstring mismatch (ELA branch outputs 128-d, combined 2176-d).
  - ``freeze_up_to`` accepts both layer names (e.g. ``"layer2"``) and integer
    indices (matching ``configs/model_config.yaml``'s ``freeze_backbone_layers: 6``).
  - ``GradCAM`` stores and cleans up forward/backward hook handles (``.remove()``),
    guards against ``None`` gradients, avoids mutating caller input tensors, and
    uses ``matplotlib.cm`` colormap fallback when OpenCV (``cv2``) is absent.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet50_Weights

from src.configs import CONFIG

logger = logging.getLogger(__name__)

# Optional OpenCV import — colormap rendering falls back cleanly to matplotlib
try:
    import cv2 as _cv2

    _HAS_CV2 = True
except ImportError:
    _cv2 = None
    _HAS_CV2 = False


# =====================================================================
# 1. CustomCNN — Baseline
# =====================================================================

class CustomCNN(nn.Module):
    """Simple 4-block CNN baseline for binary image classification."""

    def __init__(self, num_classes: int = CONFIG["model"]["num_classes"]) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 14 * 14, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=CONFIG["model"]["dropout"]),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# =====================================================================
# 2. ForgeryDetector — Dual-Stream ResNet50 + ELA CNN
# =====================================================================

class ForgeryDetector(nn.Module):
    """Dual-stream CNN for document forgery detection.

    Architecture (preserved exactly):
      RGB image -> ResNet50 backbone -> 2048-d feature vector
      ELA image -> Lightweight CNN   ->  128-d feature vector
      Concat(2048, 128) = 2176-d -> Linear(2176, 256) -> ReLU -> Dropout -> Linear(256, num_classes)
    """

    def __init__(
        self,
        num_classes: int = CONFIG["model"]["num_classes"],
        backbone: str = CONFIG["model"]["backbone"],
        pretrained: bool = CONFIG["model"]["pretrained"],
        dropout: float = CONFIG["model"]["dropout"],
        freeze_up_to: Union[str, int] = CONFIG["model"]["freeze_backbone_up_to"],
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone

        if backbone != "resnet50":
            raise ValueError(
                f"Unsupported backbone '{backbone}'. "
                "The preserved ForgeryDetector architecture currently supports 'resnet50'."
            )

        if pretrained:
            logger.info("Loading pretrained ResNet-50 weights (ImageNet).")
            self.rgb_backbone = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        else:
            logger.info("Initialising ResNet-50 with random weights.")
            self.rgb_backbone = models.resnet50(weights=None)

        self._freeze_backbone(freeze_up_to)

        rgb_feature_dim: int = self.rgb_backbone.fc.in_features  # 2048
        self.rgb_backbone.fc = nn.Identity()

        self.ela_branch = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        ela_feature_dim = 128
        combined_dim = rgb_feature_dim + ela_feature_dim  # 2176

        self.fusion_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

        logger.info(
            "ForgeryDetector built | backbone=%s | pretrained=%s | freeze_up_to=%s | fusion=%d->%d",
            backbone,
            pretrained,
            freeze_up_to,
            combined_dim,
            num_classes,
        )

    def _freeze_backbone(self, freeze_up_to: Union[str, int]) -> None:
        layer_names: List[str] = [
            "conv1",
            "bn1",
            "relu",
            "maxpool",
            "layer1",
            "layer2",
            "layer3",
            "layer4",
        ]
        if isinstance(freeze_up_to, int):
            freeze_idx = max(0, min(freeze_up_to - 1, len(layer_names) - 1))
        else:
            try:
                freeze_idx = layer_names.index(freeze_up_to)
            except ValueError:
                logger.warning(
                    "Unknown layer '%s'; freezing up to 'layer2' by default.",
                    freeze_up_to,
                )
                freeze_idx = layer_names.index("layer2")

        frozen_layers = set(layer_names[: freeze_idx + 1])
        frozen_count = 0
        for name, param in self.rgb_backbone.named_parameters():
            if name.split(".")[0] in frozen_layers:
                param.requires_grad = False
                frozen_count += 1

        logger.info(
            "Froze %d parameter tensors in ResNet layers: %s",
            frozen_count,
            layer_names[: freeze_idx + 1],
        )

    def forward(self, rgb: torch.Tensor, ela: torch.Tensor) -> torch.Tensor:
        rgb_features = self.rgb_backbone(rgb)  # (B, 2048)
        ela_features = self.ela_branch(ela).view(ela.size(0), -1)  # (B, 128)
        combined = torch.cat([rgb_features, ela_features], dim=1)  # (B, 2176)
        return self.fusion_head(combined)

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = True
        logger.info("All parameters unfrozen — full fine-tuning enabled.")

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        logger.info(
            "Parameters — total: %s | trainable: %s | frozen: %s",
            f"{total:,}",
            f"{trainable:,}",
            f"{frozen:,}",
        )
        return {"total": total, "trainable": trainable, "frozen": frozen}


# =====================================================================
# 3. Grad-CAM — Explainability (hook-safe, optional cv2)
# =====================================================================

def _apply_jet_colormap(cam_uint8: np.ndarray) -> np.ndarray:
    """Convert (H, W) uint8 heatmap into (H, W, 3) uint8 RGB JET image."""
    if _HAS_CV2:
        bgr = _cv2.applyColorMap(cam_uint8, _cv2.COLORMAP_JET)
        return _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
    import matplotlib

    cmap = matplotlib.colormaps["jet"]
    rgba = cmap(cam_uint8.astype(np.float32) / 255.0)
    return np.uint8(np.clip(rgba[..., :3] * 255.0, 0, 255))


class GradCAM:
    """Gradient-weighted Class Activation Mapping with proper hook lifecycle."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(
        self,
        module: nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self,
        module: nn.Module,
        grad_input: Tuple[torch.Tensor, ...],
        grad_output: Tuple[torch.Tensor, ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def remove(self) -> None:
        """Detach registered PyTorch hooks to prevent memory leaks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._activations = None
        self._gradients = None

    def __del__(self) -> None:
        try:
            self.remove()
        except Exception:
            pass

    def generate_heatmap(
        self,
        rgb: torch.Tensor,
        ela: torch.Tensor,
        target_class: Optional[int] = None,
        original_image: Optional[np.ndarray] = None,
        alpha: float = 0.45,
    ) -> np.ndarray:
        """Generate a Grad-CAM heatmap overlay as an (H, W, 3) uint8 RGB array."""
        self.model.eval()
        device = next(self.model.parameters()).device

        # Work on detached clone so caller tensors are never mutated
        rgb_in = rgb.detach().to(device).requires_grad_(True)
        ela_in = ela.detach().to(device)

        self._activations = None
        self._gradients = None

        output = self.model(rgb_in, ela_in)
        if target_class is None:
            target_class = int(output.argmax(dim=1).item())

        self.model.zero_grad(set_to_none=True)
        output[0, target_class].backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError(
                "Grad-CAM failed to capture activations or gradients. "
                "Ensure target_layer is trainable (requires_grad=True) and used in forward()."
            )

        weights = self._gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam_max = cam.max()
        if cam_max > 0:
            cam = cam / cam_max

        target_h = int(original_image.shape[0]) if original_image is not None else int(rgb.shape[-2])
        target_w = int(original_image.shape[1]) if original_image is not None else int(rgb.shape[-1])
        cam = F.interpolate(
            cam,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        heatmap = _apply_jet_colormap(np.uint8(np.clip(255.0 * cam_np, 0, 255)))

        if original_image is not None:
            overlay = (
                alpha * heatmap.astype(np.float32)
                + (1.0 - alpha) * original_image.astype(np.float32)
            )
            return np.clip(overlay, 0, 255).astype(np.uint8)

        return heatmap
