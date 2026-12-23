"""DocuVerify (DocuGuard AI) — Error Level Analysis (ELA) Module.

Generates JPEG re-compression error maps for forensic visualization and
for the ELA stream of the dual-stream ForgeryDetector CNN.

Improvements in Stage 2:
  - Applies EXIF orientation normalization (``ImageOps.exif_transpose``) so
    mobile photos of receipts/invoices are oriented consistently.
  - Exposes ``generate_ela_from_pil()`` so training and inference can share
    the exact same in-memory image (and optional JPEG normalization) without
    re-reading files from disk.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageOps

from src.configs import CONFIG

logger = logging.getLogger(__name__)


def load_oriented_rgb(image_path: Union[str, Path]) -> Image.Image:
    """Open an image file, apply EXIF orientation, and convert to RGB."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    with Image.open(image_path) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB")


def normalize_to_jpeg(image: Image.Image, quality: int = 95) -> Image.Image:
    """Re-encode a PIL RGB image through JPEG once to mitigate format bias.

    Useful when training datasets contain mixed lossless (PNG/TIF) and lossy
    (JPG) classes (e.g., FindItAgain or CASIA v2.0), preventing the CNN from
    using file-format compression artifacts as a shortcut instead of learning
    tampering cues.
    """
    if not 1 <= quality <= 95:
        raise ValueError(f"JPEG quality must be 1–95, got {quality}")
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as re_encoded:
        return re_encoded.convert("RGB")


def generate_ela_from_pil(
    original: Image.Image,
    quality: int = CONFIG["ela"]["quality"],
    scale: int = CONFIG["ela"]["scale"],
) -> np.ndarray:
    """Generate an ELA NumPy array (H, W, 3) uint8 from an in-memory PIL image."""
    if not 1 <= quality <= 95:
        raise ValueError(f"JPEG quality must be 1–95, got {quality}")

    rgb = original.convert("RGB")

    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    with Image.open(buffer) as resaved_img:
        resaved = resaved_img.convert("RGB")

    ela_image = ImageChops.difference(rgb, resaved)
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    return np.array(ela_image, dtype=np.uint8)


def generate_ela(
    image_path: Union[str, Path],
    quality: int = CONFIG["ela"]["quality"],
    scale: int = CONFIG["ela"]["scale"],
) -> np.ndarray:
    """Generate an Error Level Analysis (ELA) image from disk.

    Args:
        image_path: Path to the source image (any format Pillow supports).
        quality:    JPEG re-save quality (1–95).
        scale:      Brightness multiplier applied to the difference image.

    Returns:
        np.ndarray: ELA image as an (H, W, 3) uint8 NumPy array.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not 1 <= quality <= 95:
        raise ValueError(f"JPEG quality must be 1–95, got {quality}")

    logger.debug(
        "Generating ELA for '%s' (quality=%d, scale=%d)",
        image_path.name,
        quality,
        scale,
    )

    original = load_oriented_rgb(image_path)
    ela_array = generate_ela_from_pil(original, quality=quality, scale=scale)
    logger.debug("ELA generated — shape: %s", ela_array.shape)
    return ela_array


def save_ela(
    image_path: Union[str, Path],
    output_path: Union[str, Path],
    quality: int = CONFIG["ela"]["quality"],
    scale: int = CONFIG["ela"]["scale"],
) -> Path:
    """Generate and save an ELA image to *output_path*."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ela_array = generate_ela(image_path, quality=quality, scale=scale)
    Image.fromarray(ela_array).save(output_path)

    logger.info("Saved ELA -> %s", output_path)
    return output_path


_IMAGE_EXTENSIONS: set = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def batch_generate_ela(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    quality: int = CONFIG["ela"]["quality"],
    scale: int = CONFIG["ela"]["scale"],
) -> int:
    """Generate ELA images for every image inside *input_dir*."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    processed = 0
    skipped = 0

    for img_path in sorted(input_dir.rglob("*")):
        if img_path.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue
        relative = img_path.relative_to(input_dir)
        ela_output = output_dir / relative.with_suffix(".png")
        try:
            save_ela(img_path, ela_output, quality=quality, scale=scale)
            processed += 1
        except Exception as exc:
            logger.warning("Skipping '%s': %s", img_path.name, exc)
            skipped += 1

    logger.info(
        "Batch ELA complete — processed: %d, skipped: %d", processed, skipped
    )
    return processed
