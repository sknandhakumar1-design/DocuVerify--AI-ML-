"""DocuVerify (DocuGuard AI) — Forgery Detection Datasets & DataLoaders.

Supports:
  1. **FindItAgain** (primary document/receipt forgery dataset):
     Accepts the official CSV/annotation layout (``train.txt``, ``val.txt``,
     ``test.txt``, or ``annotations/*.csv``) AND folder-based layouts
     (``authentic/`` + ``forged/`` or ``real/`` + ``fake/`` or ``Au/`` + ``Tp/``).
  2. **CASIA v2.0** / generic binary folder layout (``Au/`` + ``Tp/``)
     as a secondary benchmark option.

Stage 2 fixes applied:
  - **Synchronized spatial augmentations** applied identically to BOTH RGB
    and ELA images so pixel correspondence between the dual streams is preserved.
  - **Stratified, reproducible train/val/test splitting** with optional
    persistence to a JSON split manifest (``split_manifest.json``).
  - **Skips and logs corrupt/unreadable images** during indexing rather than
    silently substituting black placeholders with original labels.
  - **Single directory scan** (previously scanned 4 times).
  - **Windows-safe default ``num_workers=0``** (configurable via CLI/config).
  - **Optional JPEG format normalization** (``normalize_jpeg_quality``) to
    mitigate lossless-vs-lossy format bias during training.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from src.configs import CONFIG
from src.forgery_detection.ela import (
    generate_ela_from_pil,
    load_oriented_rgb,
    normalize_to_jpeg,
)

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

LABEL_MAP: Dict[str, int] = {"authentic": 0, "tampered": 1}
LABEL_NAMES: Dict[int, str] = {0: "authentic", 1: "tampered"}

IMAGENET_MEAN: List[float] = CONFIG["imagenet_mean"]
IMAGENET_STD: List[float] = CONFIG["imagenet_std"]


# ---------------------------------------------------------------------------
# Synchronized Dual-Stream Transforms
# ---------------------------------------------------------------------------

def _apply_dual_transforms(
    rgb_img: Image.Image,
    ela_img: Image.Image,
    image_size: int,
    is_train: bool,
    rotation_degrees: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply IDENTICAL geometric augmentations to RGB and ELA images.

    Photometric jitter (brightness/contrast/saturation/hue) is applied ONLY to
    the RGB stream so the ELA error map signal is not artificially distorted.
    """
    rgb = rgb_img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    ela = ela_img.resize((image_size, image_size), Image.Resampling.BILINEAR)

    if is_train:
        # Synchronized horizontal flip
        if random.random() < 0.5:
            rgb = TF.hflip(rgb)
            ela = TF.hflip(ela)

        # Synchronized rotation
        if rotation_degrees > 0:
            angle = random.uniform(-rotation_degrees, rotation_degrees)
            rgb = TF.rotate(rgb, angle)
            ela = TF.rotate(ela, angle)

        # Photometric jitter on RGB only
        jitter = transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
        )
        rgb = jitter(rgb)

    rgb_tensor = TF.normalize(TF.to_tensor(rgb), mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ela_tensor = TF.normalize(TF.to_tensor(ela), mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return rgb_tensor, ela_tensor


# ---------------------------------------------------------------------------
# Sample Discovery & Validation Helpers
# ---------------------------------------------------------------------------

def _validate_image_file(path: Path) -> bool:
    """Return True if path exists and Pillow can open its header cleanly."""
    if not path.is_file():
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception as exc:
        logger.warning("Skipping corrupt/unreadable image '%s': %s", path, exc)
        return False


def _parse_label_token(token: str) -> Optional[int]:
    """Map common binary dataset label strings/ints to 0 (authentic) / 1 (tampered)."""
    clean = str(token).strip().lower()
    if clean in {"0", "authentic", "real", "genuine", "clean", "original", "false", "no"}:
        return 0
    if clean in {"1", "tampered", "forged", "fake", "fraud", "modified", "true", "yes"}:
        return 1
    return None


def discover_folder_samples(
    root_dir: Path,
    authentic_names: Sequence[str] = ("Au", "authentic", "real", "genuine"),
    tampered_names: Sequence[str] = ("Tp", "tampered", "forged", "fake", "fraud"),
    validate_images: bool = True,
) -> List[Tuple[Path, int]]:
    """Scan binary class subdirectories under *root_dir*."""
    samples: List[Tuple[Path, int]] = []
    found_any_dir = False

    for name in authentic_names:
        sub = root_dir / name
        if sub.is_dir():
            found_any_dir = True
            for p in sorted(sub.rglob("*")):
                if p.suffix.lower() in _IMAGE_EXTENSIONS:
                    if not validate_images or _validate_image_file(p):
                        samples.append((p, LABEL_MAP["authentic"]))

    for name in tampered_names:
        sub = root_dir / name
        if sub.is_dir():
            found_any_dir = True
            for p in sorted(sub.rglob("*")):
                if p.suffix.lower() in _IMAGE_EXTENSIONS:
                    if not validate_images or _validate_image_file(p):
                        samples.append((p, LABEL_MAP["tampered"]))

    if not found_any_dir:
        logger.warning(
            "No binary class folders found under %s (checked %s / %s).",
            root_dir,
            list(authentic_names),
            list(tampered_names),
        )
    return samples


def _read_finditagain_csv(
    csv_path: Path,
    root_dir: Path,
    validate_images: bool = True,
) -> List[Tuple[Path, int]]:
    """Parse FindItAgain CSV/TSV annotation files (supports official columns)."""
    samples: List[Tuple[Path, int]] = []
    # Find possible image directories under root_dir
    search_dirs = [
        root_dir,
        root_dir / "train",
        root_dir / "val",
        root_dir / "test",
        root_dir / "images",
        root_dir / "img",
        csv_path.parent,
    ]
    # Also include any immediate subdirectory containing images
    if root_dir.is_dir():
        for child in root_dir.iterdir():
            if child.is_dir() and child not in search_dirs:
                search_dirs.append(child)

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        sample_head = f.read(1024)
        f.seek(0)
        delimiter = "\t" if "\t" in sample_head and "," not in sample_head else ","
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            return []

        lower_map = {col.strip().lower(): col for col in reader.fieldnames}
        img_col = next(
            (lower_map[c] for c in ("image", "filename", "file", "img", "image_path", "path") if c in lower_map),
            None,
        )
        lbl_col = next(
            (lower_map[c] for c in ("forged", "is_forged", "label", "tampered", "class", "target") if c in lower_map),
            None,
        )
        if img_col is None or lbl_col is None:
            return []

        for row in reader:
            rel_name = (row.get(img_col) or "").strip()
            label = _parse_label_token(row.get(lbl_col, ""))
            if not rel_name or label is None:
                continue

            resolved: Optional[Path] = None
            direct = Path(rel_name)
            if direct.is_file():
                resolved = direct
            else:
                for base in search_dirs:
                    candidate = base / rel_name
                    if candidate.is_file():
                        resolved = candidate
                        break
                    candidate_name = base / direct.name
                    if candidate_name.is_file():
                        resolved = candidate_name
                        break

            if resolved is None:
                logger.debug("FindItAgain image not found for '%s'", rel_name)
                continue
            if not validate_images or _validate_image_file(resolved):
                samples.append((resolved, label))
    return samples


def discover_finditagain_samples(
    root_dir: Path,
    validate_images: bool = True,
) -> Dict[str, List[Tuple[Path, int]]]:
    """Load FindItAgain dataset splits using official CSVs or folder fallback.

    Expected layouts supported automatically:
      Layout A (official FindItAgain splits with CSV/TXT annotations):
        ``finditagain/train.txt`` (+ ``val.txt``, ``test.txt``) with columns
        ``image,forged`` (or ``filename,label``). Images inside ``train/``,
        ``val/``, ``test/``, or ``images/``.
      Layout B (pre-split class folders):
        ``finditagain/{train,val,test}/{authentic,forged}/...``
      Layout C (single-root class folders):
        ``finditagain/{authentic,forged}/...`` or ``{Au,Tp}/...``

    Returns:
        Dict with keys ``"train"``, ``"val"``, ``"test"`` (if pre-split) OR
        ``"all"`` (if unsplit, to be stratified downstream).
    """
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        raise FileNotFoundError(
            f"FindItAgain dataset directory not found: {root_dir}\n"
            "See data/README.md for exact download and directory instructions."
        )

    # Layout A: official split annotation files (train.txt/csv, val.txt/csv, test.txt/csv)
    split_files: Dict[str, Optional[Path]] = {}
    for split_name in ("train", "val", "test"):
        found = next(
            (root_dir / f"{split_name}{ext}" for ext in (".txt", ".csv") if (root_dir / f"{split_name}{ext}").is_file()),
            None,
        )
        split_files[split_name] = found

    if split_files["train"] is not None:
        splits: Dict[str, List[Tuple[Path, int]]] = {}
        for split_name, path in split_files.items():
            if path is not None:
                splits[split_name] = _read_finditagain_csv(path, root_dir, validate_images)
        if splits.get("train"):
            logger.info(
                "Loaded FindItAgain official splits from CSV/TXT: %s",
                {k: len(v) for k, v in splits.items()},
            )
            return splits

    # Layout B: pre-split subdirectories (train/val/test containing class folders)
    if (root_dir / "train").is_dir() and (root_dir / "test").is_dir():
        splits = {}
        for split_name in ("train", "val", "test"):
            sdir = root_dir / split_name
            if sdir.is_dir():
                found = discover_folder_samples(sdir, validate_images=validate_images)
                if found:
                    splits[split_name] = found
        if splits.get("train"):
            logger.info(
                "Loaded FindItAgain pre-split folders: %s",
                {k: len(v) for k, v in splits.items()},
            )
            return splits

    # Single combined CSV/TXT annotation file
    for ann_name in ("annotations.csv", "labels.csv", "metadata.csv", "finditagain.csv"):
        ann_path = root_dir / ann_name
        if ann_path.is_file():
            samples = _read_finditagain_csv(ann_path, root_dir, validate_images)
            if samples:
                logger.info("Loaded %d FindItAgain samples from %s", len(samples), ann_name)
                return {"all": samples}

    # Layout C: flat binary folders
    flat = discover_folder_samples(root_dir, validate_images=validate_images)
    if flat:
        return {"all": flat}

    raise RuntimeError(
        f"No valid FindItAgain samples found under {root_dir}. "
        "See data/README.md for the supported folder and annotation formats."
    )


# ---------------------------------------------------------------------------
# PyTorch Datasets
# ---------------------------------------------------------------------------

class DualStreamForgeryDataset(Dataset):
    """Generic dual-stream (RGB + ELA) dataset backed by an explicit sample list."""

    LABEL_MAP = LABEL_MAP
    LABEL_NAMES = LABEL_NAMES

    def __init__(
        self,
        samples: Sequence[Tuple[Union[str, Path], int]],
        split: str = "train",
        image_size: int = CONFIG["dataset"]["image_size"],
        ela_quality: int = CONFIG["ela"]["quality"],
        ela_scale: int = CONFIG["ela"]["scale"],
        rotation_degrees: float = 10.0,
        normalize_jpeg_quality: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.samples: List[Tuple[Path, int]] = [(Path(p), int(lbl)) for p, lbl in samples]
        self.split = split
        self.is_train = split == "train"
        self.image_size = image_size
        self.ela_quality = ela_quality
        self.ela_scale = ela_scale
        self.rotation_degrees = rotation_degrees
        self.normalize_jpeg_quality = normalize_jpeg_quality

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        img_path, label = self.samples[index]

        rgb_image = load_oriented_rgb(img_path)
        if self.normalize_jpeg_quality is not None:
            rgb_image = normalize_to_jpeg(rgb_image, quality=self.normalize_jpeg_quality)

        ela_array = generate_ela_from_pil(
            rgb_image,
            quality=self.ela_quality,
            scale=self.ela_scale,
        )
        ela_image = Image.fromarray(ela_array)

        rgb_tensor, ela_tensor = _apply_dual_transforms(
            rgb_img=rgb_image,
            ela_img=ela_image,
            image_size=self.image_size,
            is_train=self.is_train,
            rotation_degrees=self.rotation_degrees,
        )

        return {
            "rgb": rgb_tensor,
            "ela": ela_tensor,
            "label": label,
            "filename": img_path.name,
        }


class CASIADataset(DualStreamForgeryDataset):
    """Backward-compatible wrapper for folder-based CASIA v2.0 (Au/ and Tp/)."""

    def __init__(
        self,
        root_dir: Union[str, Path],
        transform: Any = None,  # kept for signature compatibility
        ela_quality: int = CONFIG["ela"]["quality"],
        split: str = "train",
        image_size: int = CONFIG["dataset"]["image_size"],
        ela_scale: int = CONFIG["ela"]["scale"],
        normalize_jpeg_quality: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        samples = discover_folder_samples(self.root_dir)
        super().__init__(
            samples=samples,
            split=split,
            image_size=image_size,
            ela_quality=ela_quality,
            ela_scale=ela_scale,
            normalize_jpeg_quality=normalize_jpeg_quality,
        )
        logger.info("CASIADataset (%s) — %d samples | root: %s", split, len(self.samples), self.root_dir)


# ---------------------------------------------------------------------------
# Stratified Split Helper + Manifest Persistence
# ---------------------------------------------------------------------------

def stratified_split_samples(
    samples: Sequence[Tuple[Path, int]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """Perform reproducible stratified train / val / test split."""
    if not samples:
        raise ValueError("Cannot split an empty sample list.")
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError(
            f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}"
        )

    items = list(samples)
    labels = [lbl for _, lbl in items]
    can_stratify = len(set(labels)) >= 2 and min(labels.count(c) for c in set(labels)) >= 3

    holdout_ratio = 1.0 - train_ratio
    train_items, temp_items = train_test_split(
        items,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=labels if can_stratify else None,
    )

    temp_labels = [lbl for _, lbl in temp_items]
    can_stratify_temp = (
        len(set(temp_labels)) >= 2 and min(temp_labels.count(c) for c in set(temp_labels)) >= 2
    )
    if val_ratio == 0.0:
        return train_items, [], temp_items

    val_share_of_temp = val_ratio / holdout_ratio
    val_items, test_items = train_test_split(
        temp_items,
        train_size=val_share_of_temp,
        random_state=seed,
        stratify=temp_labels if can_stratify_temp else None,
    )
    return train_items, val_items, test_items


def _save_split_manifest(
    manifest_path: Path,
    dataset_name: str,
    seed: int,
    train_items: Sequence[Tuple[Path, int]],
    val_items: Sequence[Tuple[Path, int]],
    test_items: Sequence[Tuple[Path, int]],
) -> None:
    def _summarize(items: Sequence[Tuple[Path, int]]) -> Dict[str, Any]:
        return {
            "count": len(items),
            "authentic": sum(1 for _, l in items if l == 0),
            "tampered": sum(1 for _, l in items if l == 1),
            "files": [{"path": str(p), "label": l} for p, l in items],
        }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": dataset_name,
        "seed": seed,
        "splits": {
            "train": _summarize(train_items),
            "val": _summarize(val_items),
            "test": _summarize(test_items),
        },
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved split manifest -> %s", manifest_path)


def _default_num_workers() -> int:
    return 0 if os.name == "nt" else min(4, os.cpu_count() or 1)


def get_dataloaders(
    root_dir: Union[str, Path] = CONFIG["dataset"]["root_dir"],
    batch_size: int = CONFIG["dataset"]["batch_size"],
    num_workers: Optional[int] = None,
    train_ratio: float = CONFIG["dataset"]["train_ratio"],
    val_ratio: float = CONFIG["dataset"]["val_ratio"],
    image_size: int = CONFIG["dataset"]["image_size"],
    ela_quality: int = CONFIG["ela"]["quality"],
    ela_scale: int = CONFIG["ela"]["scale"],
    seed: int = 42,
    dataset_type: str = "finditagain",
    normalize_jpeg_quality: Optional[int] = None,
    manifest_path: Optional[Union[str, Path]] = None,
    validate_images: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible stratified train/val/test DataLoaders.

    Args:
        dataset_type: ``"finditagain"`` (primary) or ``"casia"`` / ``"folders"``.
    """
    root_path = Path(root_dir)
    if num_workers is None:
        num_workers = _default_num_workers()

    dtype = dataset_type.lower()
    if dtype == "finditagain":
        discovered = discover_finditagain_samples(root_path, validate_images=validate_images)
        if "all" in discovered:
            train_items, val_items, test_items = stratified_split_samples(
                discovered["all"],
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=seed,
            )
        else:
            train_raw = discovered["train"]
            test_items = discovered.get("test", [])
            if "val" in discovered and discovered["val"]:
                train_items = train_raw
                val_items = discovered["val"]
            else:
                # Carve stratified 80/20 validation split out of train with zero dropped samples
                raw_labels = [lbl for _, lbl in train_raw]
                can_strat = len(set(raw_labels)) >= 2 and min(raw_labels.count(c) for c in set(raw_labels)) >= 2
                train_items, val_items = train_test_split(
                    train_raw,
                    test_size=0.20,
                    random_state=seed,
                    stratify=raw_labels if can_strat else None,
                )
    else:
        all_samples = discover_folder_samples(root_path, validate_images=validate_images)
        if not all_samples:
            raise RuntimeError(f"No valid images found under {root_path}")
        train_items, val_items, test_items = stratified_split_samples(
            all_samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

    if manifest_path is not None:
        _save_split_manifest(
            Path(manifest_path), dtype, seed, train_items, val_items, test_items
        )

    logger.info(
        "Dataset '%s' split — train: %d (Au=%d, Tp=%d) | val: %d (Au=%d, Tp=%d) | test: %d (Au=%d, Tp=%d)",
        dtype,
        len(train_items), sum(1 for _, l in train_items if l == 0), sum(1 for _, l in train_items if l == 1),
        len(val_items), sum(1 for _, l in val_items if l == 0), sum(1 for _, l in val_items if l == 1),
        len(test_items), sum(1 for _, l in test_items if l == 0), sum(1 for _, l in test_items if l == 1),
    )

    train_ds = DualStreamForgeryDataset(
        train_items,
        split="train",
        image_size=image_size,
        ela_quality=ela_quality,
        ela_scale=ela_scale,
        normalize_jpeg_quality=normalize_jpeg_quality,
    )
    val_ds = DualStreamForgeryDataset(
        val_items,
        split="val",
        image_size=image_size,
        ela_quality=ela_quality,
        ela_scale=ela_scale,
        normalize_jpeg_quality=normalize_jpeg_quality,
    )
    test_ds = DualStreamForgeryDataset(
        test_items,
        split="test",
        image_size=image_size,
        ela_quality=ela_quality,
        ela_scale=ela_scale,
        normalize_jpeg_quality=normalize_jpeg_quality,
    )

    pin_memory = torch.cuda.is_available()
    drop_last = len(train_ds) > batch_size

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
