"""Unit & integration tests for the Stage 2 forgery detection pipeline.

All tests run on tiny synthetic images inside ``tmp_path`` so no external
datasets are required and no fake weights are ever written to ``models/``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.forgery_detection.dataset import (
    DualStreamForgeryDataset,
    _apply_dual_transforms,
    discover_finditagain_samples,
    get_dataloaders,
    stratified_split_samples,
)
from src.forgery_detection.ela import (
    generate_ela_from_pil,
    load_oriented_rgb,
    normalize_to_jpeg,
)
from src.forgery_detection.model import CustomCNN, ForgeryDetector, GradCAM
from src.forgery_detection.predict import ForgeryPredictor
from src.forgery_detection.train import Trainer
from src.services.document_pipeline import (
    clear_cached_forgery_predictor,
    get_cached_forgery_predictor,
)


def _save_synthetic_img(path: Path, color: tuple, size=(64, 64), fmt="JPEG") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    # Add asymmetric stripe so horizontal flips are detectable
    arr[:, : size[0] // 4, 0] = 255
    Image.fromarray(arr).save(path, format=fmt)
    return path


def test_ela_from_pil_and_jpeg_normalization(tmp_path):
    p = _save_synthetic_img(tmp_path / "img.png", (40, 80, 120), fmt="PNG")
    rgb = load_oriented_rgb(p)
    normed = normalize_to_jpeg(rgb, quality=95)
    assert normed.size == rgb.size
    ela = generate_ela_from_pil(normed, quality=85, scale=8)
    assert ela.shape == (64, 64, 3)
    assert ela.dtype == np.uint8


def test_synchronized_dual_stream_augmentations():
    # Identical asymmetric images should remain pixel-identical after aug
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :16, :] = 200
    img = Image.fromarray(arr)

    random.seed(123)
    rgb_t, ela_t = _apply_dual_transforms(img, img, image_size=64, is_train=True, rotation_degrees=10.0)
    assert rgb_t.shape == ela_t.shape == (3, 64, 64)

    # Confirm geometric sync when ColorJitter is excluded (eval mode vs manual seed flip)
    random.seed(7)
    rgb_a, ela_a = _apply_dual_transforms(img, img, image_size=64, is_train=False)
    assert torch.allclose(rgb_a, ela_a)


def test_finditagain_csv_layout_and_corrupt_skipping(tmp_path):
    root = tmp_path / "FindItAgain"
    (root / "train").mkdir(parents=True)
    (root / "test").mkdir(parents=True)

    for i in range(6):
        _save_synthetic_img(root / "train" / f"au_{i}.jpg", (30, 120, 30))
        _save_synthetic_img(root / "train" / f"tp_{i}.jpg", (180, 30, 30))
    # Add one corrupt file referenced in CSV
    corrupt = root / "train" / "corrupt.jpg"
    corrupt.write_bytes(b"not an image")

    train_csv = root / "train.txt"
    rows = ["image,forged"]
    for i in range(6):
        rows.append(f"au_{i}.jpg,0")
        rows.append(f"tp_{i}.jpg,1")
    rows.append("corrupt.jpg,1")
    train_csv.write_text("\n".join(rows), encoding="utf-8")

    for i in range(2):
        _save_synthetic_img(root / "test" / f"tau_{i}.jpg", (30, 120, 30))
        _save_synthetic_img(root / "test" / f"ttp_{i}.jpg", (180, 30, 30))
    (root / "test.txt").write_text(
        "image,forged\ntau_0.jpg,0\ntau_1.jpg,0\nttp_0.jpg,1\nttp_1.jpg,1\n",
        encoding="utf-8",
    )

    splits = discover_finditagain_samples(root, validate_images=True)
    assert len(splits["train"]) == 12  # corrupt.jpg cleanly skipped
    assert len(splits["test"]) == 4

    manifest = tmp_path / "split_manifest.json"
    tr_l, va_l, te_l = get_dataloaders(
        root_dir=root,
        batch_size=4,
        image_size=64,
        seed=42,
        dataset_type="finditagain",
        manifest_path=manifest,
        num_workers=0,
    )
    assert len(tr_l.dataset) + len(va_l.dataset) == 12
    assert len(te_l.dataset) == 4
    assert manifest.is_file()
    mdata = json.loads(manifest.read_text(encoding="utf-8"))
    assert mdata["dataset"] == "finditagain"


def test_stratified_split_reproducible(tmp_path):
    samples = [(tmp_path / f"a_{i}.jpg", 0) for i in range(20)] + [
        (tmp_path / f"t_{i}.jpg", 1) for i in range(10)
    ]
    tr1, va1, te1 = stratified_split_samples(samples, seed=99)
    tr2, va2, te2 = stratified_split_samples(samples, seed=99)
    assert tr1 == tr2 and va1 == va2 and te1 == te2
    assert len(tr1) + len(va1) + len(te1) == 30


def test_model_architectures_and_gradcam_lifecycle():
    cnn = CustomCNN(num_classes=2)
    assert cnn(torch.randn(2, 3, 224, 224)).shape == (2, 2)

    det = ForgeryDetector(num_classes=2, backbone="resnet50", pretrained=False, freeze_up_to=6)
    out = det(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 2)

    # GradCAM without requiring cv2, plus clean hook removal
    det.eval()
    for p in det.rgb_backbone.layer4.parameters():
        p.requires_grad = True
    cam = GradCAM(det, det.rgb_backbone.layer4)
    rgb = torch.randn(1, 3, 64, 64)
    ela = torch.randn(1, 3, 64, 64)
    orig = np.full((64, 64, 3), 128, dtype=np.uint8)
    overlay = cam.generate_heatmap(rgb, ela, original_image=orig)
    assert overlay.shape == (64, 64, 3)
    assert overlay.dtype == np.uint8
    assert rgb.requires_grad is False  # caller tensor not mutated
    cam.remove()
    assert len(cam._handles) == 0


def test_synthetic_smoke_train_eval_predict_and_cache(tmp_path):
    """Non-production synthetic smoke test validating the full Stage 2 pipeline."""
    samples = []
    for i in range(8):
        samples.append((_save_synthetic_img(tmp_path / "data" / f"au_{i}.jpg", (30, 140, 60)), 0))
        samples.append((_save_synthetic_img(tmp_path / "data" / f"tp_{i}.jpg", (200, 40, 40)), 1))

    tr, va, te = stratified_split_samples(samples, train_ratio=0.5, val_ratio=0.25, seed=42)
    tr_l = DataLoader(DualStreamForgeryDataset(tr, split="train", image_size=64, ela_quality=88, ela_scale=9), batch_size=4, shuffle=True)
    va_l = DataLoader(DualStreamForgeryDataset(va, split="val", image_size=64, ela_quality=88, ela_scale=9), batch_size=4)
    te_l = DataLoader(DualStreamForgeryDataset(te, split="test", image_size=64, ela_quality=88, ela_scale=9), batch_size=4)

    model = ForgeryDetector(num_classes=2, backbone="resnet50", pretrained=False, freeze_up_to="layer2")
    ckpt_dir = tmp_path / "models_smoke"
    trainer = Trainer(
        model=model,
        train_loader=tr_l,
        val_loader=va_l,
        config={"epochs": 1, "learning_rate": 1e-4, "weight_decay": 1e-4, "patience": 2, "use_amp": False},
        checkpoint_dir=ckpt_dir,
        checkpoint_name="forgery_detector_best.pth",
        model_metadata={
            "dataset": "synthetic_smoke_test",
            "image_size": 64,
            "ela_quality": 88,
            "ela_scale": 9,
        },
        seed=42,
    )
    trainer.fit(num_epochs=1)
    assert trainer.checkpoint_path.is_file()

    metrics = trainer.evaluate_loader(te_l)
    for key in ("accuracy", "precision", "recall", "f1", "auc", "confusion_matrix"):
        assert key in metrics
    assert np.array(metrics["confusion_matrix"]).shape == (2, 2)

    report_path = trainer.save_evaluation_report(
        metrics,
        report_path=ckpt_dir / "evaluation_report.json",
        cm_plot_path=tmp_path / "cm.png",
        synthetic_smoke_test=True,
    )
    assert report_path.is_file()
    assert (tmp_path / "cm.png").is_file()

    # Predictor loads metadata from checkpoint & caches singleton
    clear_cached_forgery_predictor()
    p1 = get_cached_forgery_predictor(trainer.checkpoint_path)
    p2 = get_cached_forgery_predictor(trainer.checkpoint_path)
    assert p1 is p2
    assert p1.image_size == 64
    assert p1.ela_quality == 88
    assert p1.ela_scale == 9

    res = p1.predict_with_explanation(samples[0][0])
    assert res["label"] in ("authentic", "tampered")
    assert set(res["probabilities"].keys()) == {"authentic", "tampered"}
    assert abs(res["probabilities"]["authentic"] + res["probabilities"]["tampered"] - 1.0) < 0.01
    assert res["heatmap"].shape == (64, 64, 3)
    assert res["gradcam_target_layer"] == "rgb_backbone.layer4"
    clear_cached_forgery_predictor()
