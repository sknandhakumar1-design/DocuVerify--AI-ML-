"""DocuVerify (DocuGuard AI) — OCR Sub-package.

Provides image preprocessing, text extraction (PaddleOCR / Tesseract),
and structured invoice-field parsing. Uses lazy imports so lightweight
modules like ``InvoiceParser`` and ``OCRResult`` can be imported without
requiring optional computer-vision dependencies (e.g. ``cv2``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ocr.extractor import OCRExtractor, OCRResult
    from src.ocr.parser import InvoiceData, InvoiceParser, LineItem
    from src.ocr.preprocessor import ImagePreprocessor

__all__ = [
    "ImagePreprocessor",
    "OCRExtractor",
    "OCRResult",
    "InvoiceParser",
    "InvoiceData",
    "LineItem",
]


def __getattr__(name: str):
    if name == "ImagePreprocessor":
        from src.ocr.preprocessor import ImagePreprocessor

        return ImagePreprocessor
    if name in ("OCRExtractor", "OCRResult"):
        from src.ocr import extractor

        return getattr(extractor, name)
    if name in ("InvoiceParser", "InvoiceData", "LineItem"):
        from src.ocr import parser

        return getattr(parser, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
