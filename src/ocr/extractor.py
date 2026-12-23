"""DocuGuard AI — OCR Text Extraction Module.

Supports two OCR engines:

* **PaddleOCR** (primary) — fast, accurate, GPU-capable.
* **Tesseract** (fallback) — widely available, no GPU needed.

The module auto-detects which engines are installed and falls back
gracefully with clear error messages when neither is available.

Usage::

    from src.ocr.extractor import OCRExtractor

    extractor = OCRExtractor(engine="paddleocr", language="en")
    results   = extractor.extract("receipt.jpg")

    for r in results:
        print(f"{r.text}  (confidence: {r.confidence:.2f})")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.configs import CONFIG

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# Pull OCR knobs from the central config
_OCR_CFG: dict = CONFIG["ocr"]

# ---------------------------------------------------------------------------
# Engine availability flags — set at import time
# ---------------------------------------------------------------------------
_PADDLE_AVAILABLE: bool = False
_TESSERACT_AVAILABLE: bool = False

try:
    from paddleocr import PaddleOCR  # type: ignore[import-untyped]

    _PADDLE_AVAILABLE = True
    logger.debug("PaddleOCR is available.")
except ImportError:
    logger.debug("PaddleOCR is NOT installed.")

try:
    import pytesseract  # type: ignore[import-untyped]

    _TESSERACT_AVAILABLE = True
    logger.debug("pytesseract is available.")
except ImportError:
    logger.debug("pytesseract is NOT installed.")


# ---------------------------------------------------------------------------
# Data class for a single OCR result
# ---------------------------------------------------------------------------
@dataclass
class OCRResult:
    """A single recognised text region.

    Attributes:
        bbox: Bounding box as ``[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]``
            (four corners, clockwise from top-left).
        text: Recognised text string.
        confidence: Engine confidence score in ``[0.0, 1.0]``.
    """

    bbox: List[List[float]]
    text: str
    confidence: float

    # Convenience properties ---------------------------------------------------

    @property
    def top(self) -> float:
        """Minimum y-coordinate (top edge of the bounding box)."""
        return min(pt[1] for pt in self.bbox)

    @property
    def left(self) -> float:
        """Minimum x-coordinate (left edge of the bounding box)."""
        return min(pt[0] for pt in self.bbox)

    @property
    def height(self) -> float:
        """Approximate height of the bounding box."""
        ys = [pt[1] for pt in self.bbox]
        return max(ys) - min(ys)

    @property
    def width(self) -> float:
        """Approximate width of the bounding box."""
        xs = [pt[0] for pt in self.bbox]
        return max(xs) - min(xs)


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------
class OCRExtractor:
    """Unified OCR interface supporting PaddleOCR and Tesseract.

    The constructor chooses an engine in this priority:

    1. Use the *engine* argument if the engine is installed.
    2. Otherwise try the other engine.
    3. If **neither** is installed, raise ``RuntimeError`` with
       installation instructions.

    Args:
        engine: ``'paddleocr'`` or ``'tesseract'``.
        language: ISO 639-1 language code (default ``'en'``).
        confidence_threshold: Discard results below this score.
        use_gpu: Enable GPU acceleration for PaddleOCR.
    """

    def __init__(
        self,
        engine: Optional[str] = None,
        language: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        use_gpu: Optional[bool] = None,
    ) -> None:
        # Resolve from config when not provided explicitly
        self.language: str = language or _OCR_CFG.get("language", "en")
        self.confidence_threshold: float = (
            confidence_threshold
            if confidence_threshold is not None
            else _OCR_CFG.get("confidence_threshold", 0.5)
        )
        self.use_gpu: bool = (
            use_gpu if use_gpu is not None else _OCR_CFG.get("use_gpu", False)
        )

        requested_engine = (engine or _OCR_CFG.get("engine", "paddleocr")).lower()
        self.engine: str = self._resolve_engine(requested_engine)

        # Lazily initialised engine instances (created on first call)
        self._paddle_engine: Optional[PaddleOCR] = None  # type: ignore[name-defined]
        self._tesseract_cmd: Optional[str] = _OCR_CFG.get("tesseract_cmd")

        logger.info(
            "OCRExtractor ready  |  engine=%s  lang=%s  conf_thresh=%.2f  gpu=%s",
            self.engine,
            self.language,
            self.confidence_threshold,
            self.use_gpu,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, image_path: Union[str, Path]) -> List[OCRResult]:
        """Run OCR on an image file and return sorted, filtered results.

        Args:
            image_path: Path to the image file.

        Returns:
            List of :class:`OCRResult` objects, sorted top-to-bottom
            then left-to-right.

        Raises:
            FileNotFoundError: If the file does not exist.
            RuntimeError: If the OCR engine fails unexpectedly.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        logger.info("Extracting text from file: %s", path.name)

        # Load the image as a numpy array and delegate
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")

        return self.extract_from_array(image)

    def extract_from_array(self, image: np.ndarray) -> List[OCRResult]:
        """Run OCR on an in-memory image array.

        Args:
            image: BGR ``np.ndarray``.

        Returns:
            Sorted and filtered list of :class:`OCRResult`.
        """
        if image is None or image.size == 0:
            logger.warning("Received empty image array — returning no results.")
            return []

        raw_results: List[OCRResult] = []

        if self.engine == "paddleocr":
            raw_results = self._extract_paddle(image)
        elif self.engine == "tesseract":
            raw_results = self._extract_tesseract(image)

        # Filter low-confidence results
        filtered = [
            r for r in raw_results if r.confidence >= self.confidence_threshold
        ]
        logger.info(
            "OCR results: %d total → %d after confidence filter (≥%.2f).",
            len(raw_results),
            len(filtered),
            self.confidence_threshold,
        )

        # Sort: top-to-bottom first (by top y-coord), then left-to-right
        sorted_results = sorted(filtered, key=lambda r: (r.top, r.left))
        return sorted_results

    def extract_from_pdf(
        self, pdf_path: Union[str, Path], dpi: Optional[int] = None
    ) -> List[List[OCRResult]]:
        """Extract text from a multi-page PDF.

        Each page is rasterised at *dpi* resolution and then OCR'd.

        Args:
            pdf_path: Path to the PDF file.
            dpi: Rasterisation DPI (default from config).

        Returns:
            A list of lists — one inner list of :class:`OCRResult` per
            page.

        Raises:
            FileNotFoundError: If the PDF does not exist.
            ImportError: If ``pdf2image`` is not installed.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        dpi = dpi or _OCR_CFG.get("pdf_dpi", 300)

        # pdf2image converts each page to a PIL Image
        try:
            from pdf2image import convert_from_path  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "pdf2image is required for PDF extraction but is not installed.\n"
                "Install it with:  pip install pdf2image\n"
                "You also need poppler — see https://github.com/Belval/pdf2image#readme"
            )

        logger.info("Converting PDF to images at %d DPI: %s", dpi, path.name)
        try:
            pil_pages = convert_from_path(str(path), dpi=dpi)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to rasterise PDF '{path.name}': {exc}\n"
                "Make sure poppler is installed and on your PATH."
            ) from exc

        all_page_results: List[List[OCRResult]] = []
        for page_idx, pil_img in enumerate(pil_pages):
            logger.info("OCR on page %d / %d …", page_idx + 1, len(pil_pages))
            # Convert PIL → OpenCV BGR array
            rgb_array = np.array(pil_img)
            bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
            page_results = self.extract_from_array(bgr_array)
            all_page_results.append(page_results)

        logger.info(
            "PDF extraction complete: %d pages processed.", len(all_page_results)
        )
        return all_page_results

    # ------------------------------------------------------------------
    # Private — PaddleOCR
    # ------------------------------------------------------------------

    def _get_paddle_engine(self) -> "PaddleOCR":  # type: ignore[name-defined]
        """Lazily create a PaddleOCR instance (heavy init — do once)."""
        if self._paddle_engine is None:
            logger.info("Initialising PaddleOCR engine (this may take a moment) …")
            self._paddle_engine = PaddleOCR(
                use_angle_cls=True,     # auto-rotate text
                lang=self.language,
                use_gpu=self.use_gpu,
                show_log=False,         # suppress PaddleOCR's own logs
            )
        return self._paddle_engine

    def _extract_paddle(self, image: np.ndarray) -> List[OCRResult]:
        """Run PaddleOCR on a BGR image array.

        PaddleOCR returns a nested structure::

            [
                [
                    ( [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], (text, confidence) ),
                    ...
                ]
            ]

        We flatten this into a list of :class:`OCRResult`.
        """
        try:
            engine = self._get_paddle_engine()
            # PaddleOCR expects BGR or RGB numpy arrays
            raw = engine.ocr(image, cls=True)

            results: List[OCRResult] = []

            if raw is None:
                logger.warning("PaddleOCR returned None.")
                return results

            # raw is a list of pages; for a single image there is one page
            for page in raw:
                if page is None:
                    continue
                for line in page:
                    # Each line: (bbox, (text, conf))
                    bbox = line[0]           # [[x1,y1], [x2,y2], ...]
                    text = line[1][0]        # recognised string
                    conf = float(line[1][1]) # confidence float

                    # Normalise bbox to list-of-lists of float
                    bbox_norm = [[float(x), float(y)] for x, y in bbox]

                    results.append(OCRResult(bbox=bbox_norm, text=text, confidence=conf))

            logger.debug("PaddleOCR produced %d raw detections.", len(results))
            return results

        except Exception as exc:
            logger.error("PaddleOCR extraction failed: %s", exc)
            # Attempt fallback to Tesseract if available
            if _TESSERACT_AVAILABLE:
                logger.info("Falling back to Tesseract …")
                return self._extract_tesseract(image)
            raise RuntimeError(
                f"PaddleOCR failed and Tesseract is not available: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Private — Tesseract
    # ------------------------------------------------------------------

    def _extract_tesseract(self, image: np.ndarray) -> List[OCRResult]:
        """Run Tesseract OCR on a BGR image array.

        Uses ``pytesseract.image_to_data`` which returns per-word
        bounding boxes and confidence scores.
        """
        try:
            import pytesseract  # type: ignore[import-untyped]

            # Optionally override the Tesseract binary path
            if self._tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd

            # Convert BGR → RGB (Tesseract/PIL expectation)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # image_to_data returns a TSV string with columns:
            #   level, page_num, block_num, par_num, line_num, word_num,
            #   left, top, width, height, conf, text
            data = pytesseract.image_to_data(
                rgb, lang=self.language, output_type=pytesseract.Output.DICT
            )

            results: List[OCRResult] = []
            n_entries = len(data["text"])
            for i in range(n_entries):
                text = data["text"][i].strip()
                if not text:
                    continue

                conf = int(data["conf"][i])
                if conf < 0:
                    # Tesseract uses -1 for items with no confidence
                    continue

                # Convert confidence from 0–100 int to 0.0–1.0 float
                confidence = conf / 100.0

                # Build a 4-corner bbox from (left, top, width, height)
                x = float(data["left"][i])
                y = float(data["top"][i])
                w = float(data["width"][i])
                h = float(data["height"][i])

                bbox = [
                    [x, y],             # top-left
                    [x + w, y],         # top-right
                    [x + w, y + h],     # bottom-right
                    [x, y + h],         # bottom-left
                ]

                results.append(
                    OCRResult(bbox=bbox, text=text, confidence=confidence)
                )

            logger.debug("Tesseract produced %d raw detections.", len(results))
            return results

        except Exception as exc:
            logger.error("Tesseract extraction failed: %s", exc)
            raise RuntimeError(
                f"Tesseract extraction failed: {exc}\n"
                "Make sure Tesseract is installed:\n"
                "  Windows : download from https://github.com/UB-Mannheim/tesseract/wiki\n"
                "  Linux   : sudo apt install tesseract-ocr\n"
                "  macOS   : brew install tesseract\n"
                "Then install the Python wrapper:  pip install pytesseract"
            ) from exc

    # ------------------------------------------------------------------
    # Private — Engine resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_engine(requested: str) -> str:
        """Pick the best available engine, honouring the user's preference.

        Priority:
            1. Return *requested* if that engine is installed.
            2. Otherwise return the other engine if installed.
            3. Raise if neither is available.

        Args:
            requested: ``'paddleocr'`` or ``'tesseract'``.

        Returns:
            The engine name that will actually be used.

        Raises:
            RuntimeError: If no OCR engine is installed.
        """
        if requested == "paddleocr" and _PADDLE_AVAILABLE:
            return "paddleocr"
        if requested == "tesseract" and _TESSERACT_AVAILABLE:
            return "tesseract"

        # Requested engine not available — try the other one
        if _PADDLE_AVAILABLE:
            logger.warning(
                "Requested engine '%s' is not installed — using PaddleOCR instead.",
                requested,
            )
            return "paddleocr"
        if _TESSERACT_AVAILABLE:
            logger.warning(
                "Requested engine '%s' is not installed — using Tesseract instead.",
                requested,
            )
            return "tesseract"

        raise RuntimeError(
            "No OCR engine is installed.  Please install at least one:\n"
            "  • PaddleOCR : pip install paddlepaddle paddleocr\n"
            "  • Tesseract : pip install pytesseract  (+ system binary)\n"
            "See the README for detailed instructions."
        )
