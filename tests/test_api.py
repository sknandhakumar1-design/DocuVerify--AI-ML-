"""Tests for DocuVerify FastAPI endpoints (isolated temp SQLite DB)."""

import io
import os
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.pdfgen import canvas

from src.api.main import app


def _make_pdf_bytes(lines):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 780
    for line in lines:
        c.drawString(50, y, line)
        y -= 18
    c.save()
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Create a TestClient backed by an isolated temporary SQLite database."""
    db_file = tmp_path / "test_docuverify.db"
    monkeypatch.setenv("DOCUVERIFY_DB_PATH", str(db_file))
    return TestClient(app)


@pytest.fixture
def sample_image_file():
    img = Image.fromarray(
        np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    )
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name, "JPEG", quality=95)
    tmp.close()
    yield tmp.name
    os.unlink(tmp.name)


class TestHealthEndpoint:
    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "models_loaded" in data
        assert "runtime" in data

    def test_health_contains_model_status(self, client):
        models = client.get("/health").json()["models_loaded"]
        assert "forgery_detector" in models
        assert "expense_categorizer" in models
        assert "anomaly_detector" in models


class TestCoreEndpoints:
    def test_detect_forgery_rejects_non_image(self, client):
        response = client.post(
            "/api/v1/detect-forgery",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert response.status_code == 400

    def test_detect_forgery_rejects_empty_file(self, client):
        response = client.post(
            "/api/v1/detect-forgery",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert response.status_code == 400

    def test_detect_forgery_rejects_oversized_file(self, client):
        big_bytes = b"0" * (11 * 1024 * 1024)
        response = client.post(
            "/api/v1/detect-forgery",
            files={"file": ("huge.jpg", big_bytes, "image/jpeg")},
        )
        assert response.status_code == 413

    def test_detect_forgery_no_file(self, client):
        assert client.post("/api/v1/detect-forgery").status_code == 422

    def test_detect_forgery_returns_503_without_model(self, client, sample_image_file):
        with open(sample_image_file, "rb") as f:
            response = client.post(
                "/api/v1/detect-forgery",
                files={"file": ("test.jpg", f, "image/jpeg")},
            )
        assert response.status_code in (200, 503)

    def test_extract_invoice_from_digital_pdf(self, client):
        pdf_bytes = _make_pdf_bytes([
            "ACME SUPPLIES INC",
            "Invoice No: INV-2025-101",
            "Date: 2025-02-14",
            "Subtotal: $100.00",
            "Tax: $8.00",
            "Total: $108.00",
        ])
        response = client.post(
            "/api/v1/extract-invoice",
            files={"file": ("invoice.pdf", pdf_bytes, "application/pdf")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["vendor_name"] == "ACME SUPPLIES INC"
        assert data["invoice_number"] == "INV-2025-101"
        assert data["total_amount"] == 108.0
        assert data["subtotal"] == 100.0
        assert data["tax"] == 8.0

    def test_full_analysis_image_and_ela_forensics(self, client, sample_image_file):
        with open(sample_image_file, "rb") as f:
            response = client.post(
                "/api/v1/full-analysis",
                files={"file": ("document.jpg", f, "image/jpeg")},
            )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] is not None
        assert "explainable_report" in data
        assert data["explainable_report"]["ela_forensics"]["status"] == "completed"
        assert data["explainable_report"]["ela_forensics"]["ela_image_base64"]

    def test_full_analysis_pdf_report_download_and_history(self, client):
        pdf_bytes = _make_pdf_bytes([
            "GLOBAL TECH LLC",
            "Invoice #: INV-777",
            "Date: 2025-01-20",
            "Subtotal: $200.00",
            "Tax: $20.00",
            "Total: $220.00",
        ])
        res = client.post(
            "/api/v1/full-analysis",
            files={"file": ("tech_inv.pdf", pdf_bytes, "application/pdf")},
        )
        assert res.status_code == 200
        report = res.json()
        record_id = report["id"]

        # History list contains the real record
        hist = client.get("/api/v1/history").json()
        assert hist["total"] == 1
        assert hist["items"][0]["id"] == record_id

        # Dashboard reflects exact real count
        stats = client.get("/api/v1/dashboard/stats").json()
        assert stats["total_documents"] == 1

        # PDF download returns valid PDF bytes
        pdf_res = client.get(f"/api/v1/reports/{record_id}/pdf")
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content.startswith(b"%PDF-")

        # Delete works
        assert client.delete(f"/api/v1/history/{record_id}").status_code == 200
        assert client.get(f"/api/v1/history/{record_id}").status_code == 404

    def test_compare_documents_endpoint(self, client):
        doc_a = _make_pdf_bytes([
            "ACME CORP",
            "Name: Jane Doe",
            "ID Number: ID-998877",
            "Invoice No: INV-555",
            "Date: 2025-02-01",
            "Address: 100 Market Street, Austin TX",
            "Total: $500.00",
        ])
        doc_b = _make_pdf_bytes([
            "ACME CORP",
            "Name: Jane Doe",
            "ID Number: ID-998877",
            "Invoice No: INV-555",
            "Date: 2025-02-01",
            "Address: 100 Market Street, Austin TX",
            "Total: $550.00",
        ])
        res = client.post(
            "/api/v1/compare-documents",
            files={
                "file_a": ("po.pdf", doc_a, "application/pdf"),
                "file_b": ("invoice.pdf", doc_b, "application/pdf"),
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["overall_status"] == "DISCREPANCIES_FOUND"
        assert data["summary"]["mismatched"] == 1
        assert data["summary"]["matched"] >= 5

    def test_settings_preferences_roundtrip(self, client):
        res = client.put(
            "/api/v1/settings/preferences",
            json={"ela_quality": 85, "include_heatmap": False},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["ela_quality"] == 85
        assert data["include_heatmap"] is False

        fetched = client.get("/api/v1/settings/preferences").json()
        assert fetched["ela_quality"] == 85

    def test_security_rejects_spoofed_and_corrupt_files(self, client):
        fake_jpg = client.post(
            "/api/v1/full-analysis",
            files={"file": ("spoof.jpg", b"<?php echo 1; ?>", "image/jpeg")},
        )
        assert fake_jpg.status_code == 400

        fake_pdf = client.post(
            "/api/v1/full-analysis",
            files={"file": ("spoof.pdf", b"not a pdf", "application/pdf")},
        )
        assert fake_pdf.status_code == 400

    def test_security_blocks_spa_path_traversal(self, client):
        res = client.get("/%2e%2e/%2e%2e/configs/api_config.yaml")
        assert res.status_code in (400, 404)
        assert "max_upload_size_mb" not in res.text

    def test_search_escapes_sql_wildcards(self, client):
        pdf_bytes = _make_pdf_bytes(["ACME CORP", "Total: $50.00"])
        client.post(
            "/api/v1/full-analysis",
            files={"file": ("real.pdf", pdf_bytes, "application/pdf")},
        )
        assert client.get("/api/v1/history?search=%25").json()["total"] == 0

    def test_legacy_forgery_heatmap_not_mislabeled_as_ela(self, client, sample_image_file):
        with open(sample_image_file, "rb") as f:
            data = client.post(
                "/api/v1/full-analysis",
                files={"file": ("img.jpg", f, "image/jpeg")},
            ).json()
        assert data["forgery"]["prediction_label"] == "Unavailable"
        assert data["forgery"]["heatmap_base64"] is None
        assert data["explainable_report"]["ela_forensics"]["ela_image_base64"] is not None


class TestAPIDocumentation:
    def test_swagger_docs(self, client):
        assert client.get("/docs").status_code == 200

    def test_openapi_json(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        assert response.json()["info"]["title"] == "DocuVerify"
