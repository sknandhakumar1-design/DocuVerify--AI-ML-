"""Tests for the OCR preprocessing and invoice parsing pipeline.

ImagePreprocessor tests require optional OpenCV (cv2) and are cleanly
skipped when cv2 is not installed. InvoiceParser tests run without cv2
thanks to lazy imports in ``src/ocr/__init__.py``.
"""

import os
import tempfile
from datetime import datetime

import numpy as np
import pytest
from PIL import Image, ImageDraw

try:
    import cv2 as _cv2
    HAS_CV2 = True
except ImportError:
    _cv2 = None
    HAS_CV2 = False


@pytest.fixture
def sample_receipt_image():
    """Create a synthetic receipt image with text for preprocessing testing."""
    img = Image.new("RGB", (400, 600), color="white")
    draw = ImageDraw.Draw(img)
    receipt_lines = [
        "ACME STORE",
        "123 Main Street",
        "Date: 2024-01-15",
        "Invoice #: INV-2024-001",
        "",
        "Item 1          $10.99",
        "Item 2          $25.50",
        "Item 3           $5.00",
        "",
        "Subtotal:       $41.49",
        "Tax (8%):        $3.32",
        "Total:          $44.81",
    ]
    y_pos = 20
    for line in receipt_lines:
        draw.text((20, y_pos), line, fill="black")
        y_pos += 30
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img.save(tmp.name)
    tmp.close()
    yield tmp.name
    os.unlink(tmp.name)


@pytest.mark.skipif(not HAS_CV2, reason="opencv-python (cv2) is not installed in this environment")
class TestImagePreprocessor:
    """Tests for image preprocessing pipeline (requires cv2)."""

    def test_preprocessor_init(self):
        from src.ocr.preprocessor import ImagePreprocessor

        assert ImagePreprocessor() is not None

    def test_denoise(self, sample_receipt_image):
        from src.ocr.preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor()
        img = _cv2.imread(sample_receipt_image)
        denoised = preprocessor.denoise(img)
        assert isinstance(denoised, np.ndarray)
        assert denoised.shape == img.shape

    def test_binarize(self, sample_receipt_image):
        from src.ocr.preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor()
        img = _cv2.imread(sample_receipt_image, _cv2.IMREAD_GRAYSCALE)
        binary = preprocessor.binarize(img)
        assert isinstance(binary, np.ndarray)
        assert len(np.unique(binary)) <= 256

    def test_enhance_contrast(self, sample_receipt_image):
        from src.ocr.preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor()
        img = _cv2.imread(sample_receipt_image)
        enhanced = preprocessor.enhance_contrast(img)
        assert isinstance(enhanced, np.ndarray)
        assert enhanced.shape[0] > 0


class TestInvoiceParser:
    """Tests for invoice field parsing (no cv2 dependency required)."""

    def test_parser_init(self):
        from src.ocr.parser import InvoiceParser

        assert InvoiceParser() is not None

    def test_extract_total_amount(self):
        from src.ocr.parser import InvoiceParser

        parser = InvoiceParser()
        assert parser.extract_total_amount(["Total: $44.81"]) == (44.81, "$")
        assert parser.extract_total_amount(["Grand Total: $100.00"]) == (100.0, "$")
        assert parser.extract_total_amount(["TOTAL $250.50"]) == (250.5, "$")

    def test_extract_date(self):
        from src.ocr.parser import InvoiceParser

        parser = InvoiceParser()
        assert parser.extract_date(["Date: 2024-01-15"]) == datetime(2024, 1, 15)
        assert parser.extract_date(["Date: 01/15/2024"]) == datetime(2024, 1, 15)
        assert parser.extract_date(["Date: 15-Jan-2024"]) == datetime(2024, 1, 15)

    def test_parse_returns_invoice_dataclass(self):
        from src.ocr.parser import InvoiceData, InvoiceParser

        parser = InvoiceParser()

        class MockOCRResult:
            def __init__(self, text, confidence=0.9, bbox=None):
                self.text = text
                self.confidence = confidence
                self.bbox = bbox or [[0, 0], [100, 0], [100, 20], [0, 20]]

            @property
            def height(self):
                ys = [pt[1] for pt in self.bbox]
                return max(ys) - min(ys)

        mock_results = [
            MockOCRResult("ACME STORE"),
            MockOCRResult("Date: 2024-01-15"),
            MockOCRResult("Invoice #: INV-2024-001"),
            MockOCRResult("Subtotal: $41.49"),
            MockOCRResult("Tax: $3.32"),
            MockOCRResult("Total: $44.81"),
        ]
        result = parser.parse(mock_results)
        assert isinstance(result, InvoiceData)
        assert result.vendor_name == "ACME STORE"
        assert result.invoice_number == "INV-2024-001"
        assert result.subtotal == 41.49
        assert result.tax == 3.32
        assert result.total_amount == 44.81

    def test_parse_text_helper(self):
        from src.ocr.parser import InvoiceData, InvoiceParser

        parser = InvoiceParser()
        text = "ACME CORP\nInvoice No: INV-900\nDate: 2025-03-10\nSubtotal: $100.00\nTax: $10.00\nTotal: $110.00"
        result = parser.parse_text(text)
        assert isinstance(result, InvoiceData)
        assert result.vendor_name == "ACME CORP"
        assert result.total_amount == 110.0
        assert result.tax == 10.0

    def test_extract_handles_empty_input(self):
        from src.ocr.parser import InvoiceParser

        parser = InvoiceParser()
        assert parser.extract_total_amount([]) is None
        assert parser.parse_text("").total_amount is None
