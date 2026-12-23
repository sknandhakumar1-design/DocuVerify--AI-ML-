"""DocuGuard AI — Image Pre-processing Pipeline for OCR.

This module prepares raw document images (scans, photos, screenshots)
so that downstream OCR engines achieve higher accuracy.  The pipeline
runs **in order**:

    load → deskew → denoise → enhance_contrast → binarize → (optional resize)

Every method operates on **OpenCV numpy arrays** (``np.ndarray``) in
BGR or grayscale colour space.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

from src.configs import CONFIG

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# Pull OCR-specific knobs from the central config
_OCR_CFG: dict = CONFIG["ocr"]


class ImagePreprocessor:
    """End-to-end image pre-processing for OCR.

    All public methods accept **and return** a ``np.ndarray``.  The
    convenience method :meth:`preprocess` chains every step in the
    recommended order.

    Args:
        denoise_method: ``'bilateral'`` (edge-preserving) or ``'gaussian'``.
            Defaults to the value in ``CONFIG["ocr"]["denoise_method"]``.
        binarize_method: ``'adaptive'`` (local thresholding) or ``'otsu'``
            (global thresholding).  Defaults to the config value.
        target_dpi: Target DPI for :meth:`resize_for_ocr`.  Most OCR
            engines work best at 300 DPI.

    Example::

        preprocessor = ImagePreprocessor()
        cleaned = preprocessor.preprocess("receipt_photo.jpg")
    """

    def __init__(
        self,
        denoise_method: Optional[str] = None,
        binarize_method: Optional[str] = None,
        target_dpi: Optional[int] = None,
    ) -> None:
        self.denoise_method: str = denoise_method or _OCR_CFG.get(
            "denoise_method", "bilateral"
        )
        self.binarize_method: str = binarize_method or _OCR_CFG.get(
            "binarize_method", "adaptive"
        )
        self.target_dpi: int = target_dpi or _OCR_CFG.get("target_dpi", 300)
        logger.info(
            "ImagePreprocessor initialised  |  denoise=%s  binarize=%s  dpi=%d",
            self.denoise_method,
            self.binarize_method,
            self.target_dpi,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def preprocess(
        self, image_path: Union[str, Path]
    ) -> np.ndarray:
        """Run the **full** preprocessing pipeline on a file from disk.

        Pipeline order:
            1. Load image
            2. Deskew (straighten rotated scans)
            3. Denoise (remove sensor / compression noise)
            4. Enhance contrast (CLAHE)
            5. Binarize (convert to clean black-on-white)

        Args:
            image_path: Path to the input image file.

        Returns:
            Pre-processed grayscale ``np.ndarray`` ready for OCR.

        Raises:
            FileNotFoundError: If *image_path* does not exist.
            ValueError: If the file cannot be decoded as an image.
        """
        image = self._load_image(image_path)
        image = self.deskew(image)
        image = self.denoise(image, method=self.denoise_method)
        image = self.enhance_contrast(image)
        image = self.binarize(image, method=self.binarize_method)
        logger.info("Pre-processing pipeline complete.")
        return image

    # ------------------------------------------------------------------
    # Step 1 — Deskew
    # ------------------------------------------------------------------

    def deskew(self, image: np.ndarray) -> np.ndarray:
        """Detect and correct skew using the Hough Line Transform.

        The algorithm:
            1. Convert to grayscale → edge detection (Canny).
            2. Run probabilistic Hough transform to find line segments.
            3. Compute the **median** angle of all detected lines.
            4. Rotate the image by the negative of that angle.

        If no lines are detected the image is returned unchanged.

        Args:
            image: Input BGR or grayscale image.

        Returns:
            Deskewed image (same dtype & channel count as input).
        """
        try:
            gray = self._ensure_gray(image)

            # Edge detection highlights text baselines & ruling lines
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)

            # Probabilistic Hough transform — returns line segments
            # rho=1px resolution, theta=pi/180 angular resolution
            lines = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi / 180,
                threshold=100,       # minimum vote count
                minLineLength=100,   # ignore very short segments
                maxLineGap=10,       # merge segments with small gaps
            )

            if lines is None or len(lines) == 0:
                logger.debug("Deskew: no lines detected — image left unchanged.")
                return image

            # Compute angle of each line segment w.r.t. the horizontal
            angles = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                # atan2 gives the angle in radians; convert to degrees
                angle_deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
                angles.append(angle_deg)

            # Use the median angle to be robust against outlier lines
            median_angle = float(np.median(angles))

            # Small angles (< 0.5°) are not worth correcting
            if abs(median_angle) < 0.5:
                logger.debug(
                    "Deskew: median angle %.2f° is negligible — skipping.",
                    median_angle,
                )
                return image

            logger.info("Deskew: detected skew = %.2f° — rotating.", median_angle)

            # Rotate about the image centre without cropping
            h, w = image.shape[:2]
            centre = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(
                centre, median_angle, scale=1.0
            )
            # Use white border fill so we don't introduce black bars
            deskewed = cv2.warpAffine(
                image,
                rotation_matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return deskewed

        except Exception as exc:
            logger.warning("Deskew failed (%s) — returning original image.", exc)
            return image

    # ------------------------------------------------------------------
    # Step 2 — Denoise
    # ------------------------------------------------------------------

    def denoise(
        self, image: np.ndarray, method: Optional[str] = None
    ) -> np.ndarray:
        """Remove high-frequency noise while preserving edges.

        Args:
            image: Input image (BGR or grayscale).
            method: ``'bilateral'`` for a bilateral filter (slow but
                edge-preserving) or ``'gaussian'`` for a simple Gaussian
                blur.

        Returns:
            Denoised image.
        """
        method = (method or self.denoise_method).lower()
        try:
            if method == "bilateral":
                # bilateralFilter(src, d, sigmaColor, sigmaSpace)
                #   d=9           — diameter of each pixel neighbourhood
                #   sigmaColor=75 — colour similarity weight
                #   sigmaSpace=75 — spatial proximity weight
                denoised = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
                logger.debug("Denoise: applied bilateral filter.")
            elif method == "gaussian":
                # GaussianBlur with a 5×5 kernel and auto sigma
                denoised = cv2.GaussianBlur(image, (5, 5), 0)
                logger.debug("Denoise: applied Gaussian blur (5×5).")
            else:
                logger.warning(
                    "Denoise: unknown method '%s' — falling back to bilateral.",
                    method,
                )
                denoised = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
            return denoised

        except Exception as exc:
            logger.warning("Denoise failed (%s) — returning original image.", exc)
            return image

    # ------------------------------------------------------------------
    # Step 3 — Contrast enhancement
    # ------------------------------------------------------------------

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Boost local contrast using CLAHE (Contrast Limited Adaptive
        Histogram Equalization).

        CLAHE divides the image into small tiles and applies histogram
        equalisation to each tile independently, with a clip-limit that
        prevents over-amplification of noise.

        Args:
            image: Input image (BGR or grayscale).

        Returns:
            Contrast-enhanced image (same channel count).
        """
        try:
            gray = self._ensure_gray(image)

            # clipLimit=2.0   — contrast amplification limit per tile
            # tileGridSize=(8,8) — tile dimensions for local equalisation
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            logger.debug("Enhance contrast: CLAHE applied.")
            return enhanced

        except Exception as exc:
            logger.warning(
                "Contrast enhancement failed (%s) — returning original.", exc
            )
            return image

    # ------------------------------------------------------------------
    # Step 4 — Binarise
    # ------------------------------------------------------------------

    def binarize(
        self, image: np.ndarray, method: Optional[str] = None
    ) -> np.ndarray:
        """Convert a grayscale image to binary (black text on white bg).

        Args:
            image: Grayscale or BGR image.
            method: ``'adaptive'`` for local adaptive thresholding or
                ``'otsu'`` for Otsu's global thresholding.

        Returns:
            Binary ``np.ndarray`` (dtype ``uint8``, values 0 or 255).
        """
        method = (method or self.binarize_method).lower()
        try:
            gray = self._ensure_gray(image)

            # Guard: if the image is already binary (only 0 and 255),
            # there is nothing to do.
            unique_values = np.unique(gray)
            if len(unique_values) <= 2 and set(unique_values).issubset({0, 255}):
                logger.debug("Binarize: image is already binary — skipping.")
                return gray

            if method == "adaptive":
                # adaptiveThreshold uses a weighted sum of neighbouring
                # pixel values (Gaussian-weighted) to compute the
                # threshold for each pixel independently.
                binary = cv2.adaptiveThreshold(
                    gray,
                    maxValue=255,
                    adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    thresholdType=cv2.THRESH_BINARY,
                    blockSize=11,   # neighbourhood size (must be odd)
                    C=2,            # constant subtracted from the mean
                )
                logger.debug("Binarize: adaptive thresholding applied.")
            elif method == "otsu":
                # Otsu's method picks the threshold that minimises
                # intra-class variance — excellent for bimodal histograms.
                _, binary = cv2.threshold(
                    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                logger.debug("Binarize: Otsu thresholding applied.")
            else:
                logger.warning(
                    "Binarize: unknown method '%s' — defaulting to adaptive.",
                    method,
                )
                binary = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, 11, 2,
                )
            return binary

        except Exception as exc:
            logger.warning("Binarize failed (%s) — returning original.", exc)
            return image

    # ------------------------------------------------------------------
    # Optional — Resize for target DPI
    # ------------------------------------------------------------------

    def resize_for_ocr(
        self,
        image: np.ndarray,
        target_dpi: Optional[int] = None,
        current_dpi: int = 72,
    ) -> np.ndarray:
        """Resize the image so its effective resolution matches *target_dpi*.

        The aspect ratio is preserved.  If the image is already at or
        above the target DPI, it is returned unchanged.

        Args:
            image: Input image.
            target_dpi: Desired DPI (default: value from config).
            current_dpi: Assumed DPI of the *current* image — 72 is a
                common default for screen-resolution images.

        Returns:
            Resized image.
        """
        target_dpi = target_dpi or self.target_dpi

        if current_dpi >= target_dpi:
            logger.debug("Resize: current DPI (%d) ≥ target (%d) — skipping.",
                         current_dpi, target_dpi)
            return image

        try:
            scale_factor = target_dpi / current_dpi
            h, w = image.shape[:2]
            new_w = int(w * scale_factor)
            new_h = int(h * scale_factor)

            # Guard against absurdly large images
            max_dim = _OCR_CFG.get("max_image_size", 4096)
            if max(new_w, new_h) > max_dim:
                # Scale down so the largest dimension equals max_dim
                downscale = max_dim / max(new_w, new_h)
                new_w = int(new_w * downscale)
                new_h = int(new_h * downscale)
                logger.debug(
                    "Resize: clamped to max dimension %d px.", max_dim
                )

            # INTER_CUBIC gives the best quality for up-scaling
            resized = cv2.resize(
                image, (new_w, new_h), interpolation=cv2.INTER_CUBIC
            )
            logger.info(
                "Resize: %dx%d → %dx%d (target %d DPI).",
                w, h, new_w, new_h, target_dpi,
            )
            return resized

        except Exception as exc:
            logger.warning("Resize failed (%s) — returning original.", exc)
            return image

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_gray(image: np.ndarray) -> np.ndarray:
        """Convert BGR to grayscale if necessary; leave grayscale as-is.

        Args:
            image: Input image.

        Returns:
            Single-channel grayscale ``np.ndarray``.
        """
        if image is None:
            raise ValueError("Received a None image — cannot convert to gray.")
        if len(image.shape) == 2:
            # Already single-channel
            return image
        if image.shape[2] == 1:
            return image[:, :, 0]
        # Assume BGR (OpenCV default)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _load_image(image_path: Union[str, Path]) -> np.ndarray:
        """Load an image from disk with validation.

        Args:
            image_path: File path.

        Returns:
            BGR ``np.ndarray``.

        Raises:
            FileNotFoundError: If *image_path* does not exist.
            ValueError: If the file cannot be decoded.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(
                f"Could not decode image (corrupted or unsupported format): {path}"
            )

        h, w = image.shape[:2]
        # Warn on very small images that OCR will struggle with
        if h < 50 or w < 50:
            logger.warning(
                "Image is very small (%dx%d) — OCR quality may be poor.", w, h
            )

        logger.info("Loaded image: %s  (%dx%d, %d channels).",
                     path.name, w, h, image.shape[2])
        return image
