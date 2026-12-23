"""
DocuGuard AI - Image Preprocessing Utilities
=============================================

Common image preprocessing functions used across modules.
These handle loading, resizing, normalization, and format conversion.

Usage:
    from src.utils.preprocessing import load_image, resize_image
    
    img = load_image("path/to/image.jpg")
    img_resized = resize_image(img, target_size=(224, 224))
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, Optional, Union
from PIL import Image

logger = logging.getLogger(__name__)


def load_image(
    image_path: Union[str, Path],
    color_mode: str = "rgb",
) -> np.ndarray:
    """
    Load an image from disk with error handling.
    
    Args:
        image_path: Path to the image file.
        color_mode: Color mode - 'rgb', 'bgr', or 'grayscale'.
    
    Returns:
        Image as numpy array in the requested color format.
    
    Raises:
        FileNotFoundError: If image file doesn't exist.
        ValueError: If image cannot be decoded (corrupt file).
    
    Example:
        >>> img = load_image("receipt.jpg", color_mode="rgb")
        >>> img.shape
        (480, 640, 3)
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Read image with OpenCV (loads as BGR by default)
    if color_mode == "grayscale":
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError(
            f"Failed to decode image: {image_path}. "
            "File may be corrupt or in an unsupported format."
        )
    
    # Convert BGR to RGB if requested
    if color_mode == "rgb" and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    logger.debug(f"Loaded image: {image_path} | Shape: {img.shape}")
    return img


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    keep_aspect_ratio: bool = False,
    padding_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    Resize an image to the target dimensions.
    
    Args:
        image: Input image as numpy array.
        target_size: (width, height) to resize to.
        keep_aspect_ratio: If True, pad to maintain aspect ratio.
        padding_color: Color for padding when keeping aspect ratio.
    
    Returns:
        Resized image as numpy array.
    
    Example:
        >>> img = load_image("photo.jpg")
        >>> resized = resize_image(img, target_size=(224, 224))
        >>> resized.shape
        (224, 224, 3)
    """
    target_w, target_h = target_size
    
    if keep_aspect_ratio:
        h, w = image.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Create canvas with padding color
        if len(image.shape) == 3:
            canvas = np.full((target_h, target_w, 3), padding_color, dtype=np.uint8)
        else:
            canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        
        # Center the resized image
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
        
        return canvas
    else:
        return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)


def normalize_image(
    image: np.ndarray,
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    Normalize image using ImageNet mean and std.
    
    This is a CRITICAL step for transfer learning:
    - Pre-trained models (ResNet, VGG, etc.) were trained on ImageNet
    - ImageNet images were normalized with specific mean/std values
    - Our images must be normalized the SAME WAY for the model to work correctly
    
    Args:
        image: Input image as numpy array (0-255 range).
        mean: Per-channel mean values (ImageNet defaults).
        std: Per-channel standard deviation values (ImageNet defaults).
    
    Returns:
        Normalized image as float32 numpy array.
    """
    img = image.astype(np.float32) / 255.0  # Scale to [0, 1]
    
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    
    normalized = (img - mean) / std
    
    return normalized


def convert_pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """
    Convert a PIL Image to OpenCV numpy array (RGB format).
    
    Args:
        pil_image: PIL Image object.
    
    Returns:
        Image as numpy array in RGB format.
    """
    return np.array(pil_image)


def convert_cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """
    Convert an OpenCV numpy array to PIL Image.
    
    Args:
        cv2_image: Image as numpy array (RGB format).
    
    Returns:
        PIL Image object.
    """
    if len(cv2_image.shape) == 2:
        # Grayscale
        return Image.fromarray(cv2_image, mode='L')
    else:
        return Image.fromarray(cv2_image, mode='RGB')


def validate_image_file(
    file_path: Union[str, Path],
    allowed_extensions: Optional[list] = None,
    max_size_mb: float = 10.0,
) -> bool:
    """
    Validate that a file is a valid image within size limits.
    
    Args:
        file_path: Path to the file to validate.
        allowed_extensions: List of valid extensions (e.g., ['.jpg', '.png']).
        max_size_mb: Maximum file size in megabytes.
    
    Returns:
        True if valid, False otherwise.
    
    Example:
        >>> validate_image_file("receipt.jpg", max_size_mb=5.0)
        True
    """
    file_path = Path(file_path)
    
    if allowed_extensions is None:
        allowed_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.pdf']
    
    # Check existence
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        return False
    
    # Check extension
    if file_path.suffix.lower() not in allowed_extensions:
        logger.error(
            f"Invalid file type: {file_path.suffix}. "
            f"Allowed: {allowed_extensions}"
        )
        return False
    
    # Check file size
    size_mb = file_path.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        logger.error(
            f"File too large: {size_mb:.1f}MB. "
            f"Maximum: {max_size_mb}MB"
        )
        return False
    
    return True


def create_image_grid(
    images: list,
    grid_size: Optional[Tuple[int, int]] = None,
    cell_size: Tuple[int, int] = (224, 224),
    padding: int = 5,
    background_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """
    Create a grid of images for visualization.
    
    Args:
        images: List of numpy array images.
        grid_size: (rows, cols). Auto-calculated if None.
        cell_size: (width, height) for each cell.
        padding: Pixels between cells.
        background_color: Background color (RGB).
    
    Returns:
        Grid image as numpy array.
    """
    n = len(images)
    if n == 0:
        raise ValueError("No images provided")
    
    if grid_size is None:
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
    else:
        rows, cols = grid_size
    
    cell_w, cell_h = cell_size
    
    # Create canvas
    grid_w = cols * cell_w + (cols + 1) * padding
    grid_h = rows * cell_h + (rows + 1) * padding
    grid = np.full((grid_h, grid_w, 3), background_color, dtype=np.uint8)
    
    for idx, img in enumerate(images):
        if idx >= rows * cols:
            break
        
        row = idx // cols
        col = idx % cols
        
        # Resize image to cell size
        resized = resize_image(img, cell_size)
        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        
        # Place in grid
        y = row * (cell_h + padding) + padding
        x = col * (cell_w + padding) + padding
        grid[y:y + cell_h, x:x + cell_w] = resized
    
    return grid
