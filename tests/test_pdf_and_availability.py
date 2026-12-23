"""Tests for PDF rasterization, model availability, invalid checkpoints, and pipeline separation."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from reportlab.pdfgen import canvas

from src.forgery_detection.model import ForgeryDetector
from src.services import document_pipeline as dp
from src.services.pdf_utils import rasterize_pdf_pages


def _make_pdf(path: Path, lines) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 780
    for line in lines:
        c.drawString(50, y, line)
        y -= 18
    c.save()
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _make_jpg(path: Path) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (240, 240), (220, 230, 240)).save(buf, format="JPEG", quality=92)
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def test_pdf_rasterizer_graceful_unavailable(tmp_path):
    pdf = tmp_path / "doc.pdf"
    _make_pdf(pdf, ["Hello PDF"])
    with patch("src.services.pdf_utils.detect_pdf_rasterizer", return_value=None):
        res = rasterize_pdf_pages(pdf, max_pages=3, dpi=150)
    assert res["status"] == "unavailable"
    assert res["rendered_pages"] == 0
    assert "pypdfium2" in res["reason"]


def test_pdf_rasterizer_missing_file(tmp_path):
    res = rasterize_pdf_pages(tmp_path / "missing.pdf")
    assert res["status"] == "error"


def test_full_analysis_pdf_missing_models_and_rasterizer(tmp_path, monkeypatch):
    pdf = tmp_path / "invoice.pdf"
    raw = _make_pdf(pdf, ["ACME CORP", "Invoice No: INV-1", "Subtotal: $100.00", "Tax: $10.00", "Total: $110.00"])
    monkeypatch.setattr(dp, "MODELS_DIR", tmp_path / "empty_models")
    with patch("src.services.document_pipeline.detect_pdf_rasterizer", return_value=None):
        report = dp.run_full_verification(pdf, "invoice.pdf", raw, "application/pdf")

    assert report["outcome"] == "INCONCLUSIVE"
    assert report["risk_score"] is None
    assert report["risk_score_available"] is False
    assert report["inconclusive_reason"] is not None
    assert report["forgery_analysis"]["status"] == "unavailable"
    assert report["ela_forensics"]["status"] == "unavailable"
    assert report["expense_analysis"]["status"] == "unavailable"
    assert report["anomaly_analysis"]["status"] == "unavailable"
    assert report["extraction_metadata"]["status"] == "completed"

    stage_ids = [s["id"] for s in report["pipeline_summary"]]
    assert stage_ids == [
        "ml_forgery_prediction",
        "ela_forensic_signal",
        "ocr_extraction",
        "deterministic_validation",
        "expense_categorization",
        "anomaly_detection",
    ]


def test_invalid_checkpoints_report_error_not_fake_predictions(tmp_path, monkeypatch):
    fake_models = tmp_path / "models"
    fake_models.mkdir()
    (fake_models / "forgery_detector_best.pth").write_bytes(b"corrupt torch bytes")
    (fake_models / "expense_categorizer.joblib").write_bytes(b"corrupt joblib")
    (fake_models / "anomaly_detector.joblib").write_bytes(b"corrupt joblib")
    monkeypatch.setattr(dp, "MODELS_DIR", fake_models)
    dp.clear_cached_forgery_predictor()

    img = tmp_path / "test.jpg"
    raw = _make_jpg(img)
    report = dp.run_full_verification(img, "test.jpg", raw, "image/jpeg")

    assert report["forgery_analysis"]["status"] == "error"
    assert report["forgery_analysis"]["is_forged"] is None
    assert report["forgery_analysis"]["confidence"] is None
    assert report["anomaly_analysis"]["status"] == "not_applicable"  # no total extracted
    assert report["outcome"] == "INCONCLUSIVE"
    assert report["risk_score"] is None


def test_valid_checkpoint_runs_inference_and_keeps_ela_separate(tmp_path, monkeypatch):
    fake_models = tmp_path / "models"
    fake_models.mkdir()
    ckpt_path = fake_models / "forgery_detector_best.pth"

    model = ForgeryDetector(num_classes=2, backbone="resnet50", pretrained=False, freeze_up_to="layer2")
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "metrics": {"f1": 0.5},
            "metadata": {
                "backbone": "resnet50",
                "num_classes": 2,
                "image_size": 64,
                "ela_quality": 90,
                "ela_scale": 10,
                "dataset": "unit_test_only",
            },
        },
        ckpt_path,
    )
    monkeypatch.setattr(dp, "MODELS_DIR", fake_models)
    dp.clear_cached_forgery_predictor()

    img = tmp_path / "sample.jpg"
    raw = _make_jpg(img)
    report = dp.run_full_verification(img, "sample.jpg", raw, "image/jpeg")

    assert report["forgery_analysis"]["status"] == "completed"
    assert report["forgery_analysis"]["prediction_label"] in ("Authentic", "Tampered")
    assert report["forgery_analysis"]["gradcam_target_layer"] == "rgb_backbone.layer4"
    assert report["forgery_analysis"]["heatmap_base64"] is not None
    assert report["ela_forensics"]["status"] == "completed"
    assert report["ela_forensics"]["ela_image_base64"] is not None
    assert report["forgery_analysis"]["heatmap_base64"] != report["ela_forensics"]["ela_image_base64"]
    dp.clear_cached_forgery_predictor()


def test_model_paths_discovers_categorizer_subdirectory_pattern(tmp_path, monkeypatch):
    fake_models = tmp_path / "models"
    cat_dir = fake_models / "categorizer"
    cat_dir.mkdir(parents=True)
    xgb_file = cat_dir / "xgboost_categorizer.joblib"
    xgb_file.write_bytes(b"placeholder")
    monkeypatch.setattr(dp, "MODELS_DIR", fake_models)

    paths = dp.get_model_paths()
    assert paths["expense_categorizer"] == xgb_file


def _make_multipage_pdf(path: Path, num_pages: int) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(612, 792))
    for i in range(1, num_pages + 1):
        c.drawString(50, 740, f"ACME MULTIPAGE INVOICE - PAGE {i}")
        if i == 1:
            c.drawString(50, 700, "Invoice No: MP-2026-01")
            c.drawString(50, 680, "Subtotal: $200.00")
            c.drawString(50, 660, "Tax: $20.00")
            c.drawString(50, 640, "Total: $220.00")
        c.showPage()
    c.save()
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def test_real_pypdfium2_rasterization_and_limits(tmp_path):
    pdf = tmp_path / "multipage.pdf"
    _make_multipage_pdf(pdf, num_pages=7)

    # Page limit check (7 pages -> cap at max_pages=2)
    res_pages = rasterize_pdf_pages(pdf, max_pages=2, dpi=120, save_dir=tmp_path / "pages")
    assert res_pages["status"] == "completed"
    assert res_pages["backend"] == "pypdfium2"
    assert res_pages["total_pages"] == 7
    assert res_pages["rendered_pages"] == 2
    assert res_pages["truncated"] is True
    assert len(res_pages["page_paths"]) == 2
    assert all(p.is_file() for p in res_pages["page_paths"])

    # DPI & max_dimension_px clamping check (dpi=999 clamped to 300, dim clamped to 800)
    res_clamp = rasterize_pdf_pages(pdf, max_pages=1, dpi=999, max_dimension_px=800)
    assert res_clamp["status"] == "completed"
    img = res_clamp["images"][0]
    assert img.mode == "RGB"
    assert max(img.size) <= 800


def test_real_pypdfium2_pdf_ela_temp_cleanup_and_honest_cnn_unavailable(tmp_path, monkeypatch):
    import tempfile

    pdf = tmp_path / "invoice_multi.pdf"
    raw = _make_multipage_pdf(pdf, num_pages=3)
    monkeypatch.setattr(dp, "MODELS_DIR", tmp_path / "empty_models")

    # Track any docuverify_pdf_* temp dir created in the system temp folder
    sys_tmp = Path(tempfile.gettempdir())
    before = {p.name for p in sys_tmp.glob("docuverify_pdf_*")}

    report = dp.run_full_verification(pdf, "invoice_multi.pdf", raw, "application/pdf")

    after = {p.name for p in sys_tmp.glob("docuverify_pdf_*")}
    assert after == before  # No leftover rasterization temp directories

    # PDF ELA ran on real rasterized page 1 via pypdfium2
    assert report["document_metadata"]["pdf_rasterizer"] == "pypdfium2"
    assert report["document_metadata"]["page_count"] == 3
    assert report["ela_forensics"]["status"] == "completed"
    assert report["ela_forensics"]["ela_image_base64"] is not None
    assert "pypdfium2" in report["ela_forensics"].get("source_note", "")

    # Forgery CNN, Expense, Anomaly remain honestly UNAVAILABLE (no fabricated predictions)
    assert report["forgery_analysis"]["status"] == "unavailable"
    assert report["forgery_analysis"]["is_forged"] is None
    assert report["forgery_analysis"]["confidence"] is None
    assert report["forgery_analysis"]["heatmap_base64"] is None
    assert report["expense_analysis"]["status"] == "unavailable"
    assert report["anomaly_analysis"]["status"] == "unavailable"
    assert report["outcome"] == "INCONCLUSIVE"
    assert report["risk_score"] is None
    assert report["risk_score_available"] is False
