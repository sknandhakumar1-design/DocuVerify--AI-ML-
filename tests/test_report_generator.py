"""Tests for Explainable Verification Report PDF generation."""

import base64
import io

from PIL import Image

from src.services.report_generator import build_verification_pdf


def test_build_verification_pdf_with_ela_image():
    img = Image.new("RGB", (64, 64), color=(120, 80, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    report = {
        "id": "rep-1234567890",
        "filename": "receipt.jpg",
        "timestamp": "2025-05-01T12:00:00+00:00",
        "outcome": "PENDING_REVIEW",
        "risk_level": "MEDIUM",
        "risk_score": None,
        "total_processing_time_ms": 123.4,
        "document_metadata": {
            "filename": "receipt.jpg",
            "extension": ".jpg",
            "size_bytes": 4096,
            "sha256": "deadbeef" * 8,
            "image_width": 64,
            "image_height": 64,
            "image_mode": "RGB",
        },
        "forgery_analysis": {
            "status": "unavailable",
            "reason": "Model checkpoint missing",
        },
        "expense_analysis": {"status": "unavailable", "reason": "Model missing"},
        "anomaly_analysis": {"status": "unavailable", "reason": "Model missing"},
        "ela_forensics": {
            "status": "completed",
            "method": "JPEG Error Level Analysis",
            "quality": 90,
            "scale": 10,
            "statistics": {
                "mean_error_intensity": 12.5,
                "std_error_intensity": 4.2,
                "p95_error_intensity": 20.1,
                "high_variance_pixel_ratio": 0.03,
            },
            "suspicious_regions": [
                {"region_label": "R1C2", "z_score": 2.4}
            ],
            "ela_image_base64": b64,
            "disclaimer": "Forensic indicator only.",
        },
        "extraction_metadata": {
            "status": "completed",
            "source": "pypdf",
            "is_deterministic_text": True,
            "ocr_confidence": None,
        },
        "extracted_data": {
            "vendor_name": "ACME LLC",
            "date": "2025-05-01",
            "invoice_number": "INV-42",
            "subtotal": 100.0,
            "tax": 10.0,
            "total_amount": 110.0,
            "currency": "$",
            "line_items": [],
            "raw_text": "ACME LLC\nTotal: $110.00",
        },
        "deterministic_checks": [
            {
                "id": "arithmetic_consistency",
                "category": "deterministic_rule",
                "label": "Invoice Total Arithmetic",
                "status": "pass",
                "detail": "100 + 10 = 110",
            }
        ],
        "recommendations": ["Review ELA hotspot R1C2 manually."],
    }

    pdf_bytes = build_verification_pdf(report, include_raw_text=True)
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500
