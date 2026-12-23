"""
Tests for the Error Level Analysis (ELA) module.
Run with: pytest tests/test_ela.py -v
"""

import os
import tempfile
import numpy as np
import pytest
from PIL import Image
from pathlib import Path


@pytest.fixture
def sample_image_path():
    """Create a temporary test image and return its path."""
    img = Image.fromarray(
        np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    )
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name, "JPEG", quality=95)
    tmp.close()
    yield tmp.name
    os.unlink(tmp.name)


@pytest.fixture
def sample_png_path():
    """Create a temporary PNG test image."""
    img = Image.fromarray(
        np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    )
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img.save(tmp.name, "PNG")
    tmp.close()
    yield tmp.name
    os.unlink(tmp.name)


class TestELA:
    """Tests for Error Level Analysis generation."""
    
    def test_generate_ela_returns_array(self, sample_image_path):
        """ELA should return a numpy array."""
        from src.forgery_detection.ela import generate_ela
        
        ela_image = generate_ela(sample_image_path)
        assert isinstance(ela_image, np.ndarray)
    
    def test_generate_ela_output_shape(self, sample_image_path):
        """ELA output should have same spatial dimensions as input."""
        from src.forgery_detection.ela import generate_ela
        
        original = np.array(Image.open(sample_image_path))
        ela_image = generate_ela(sample_image_path)
        
        # Height and width should match
        assert ela_image.shape[0] == original.shape[0]
        assert ela_image.shape[1] == original.shape[1]
    
    def test_generate_ela_different_quality(self, sample_image_path):
        """Different quality levels should produce different ELA outputs."""
        from src.forgery_detection.ela import generate_ela
        
        ela_q90 = generate_ela(sample_image_path, quality=90)
        ela_q50 = generate_ela(sample_image_path, quality=50)
        
        # Different quality should give different results
        assert not np.array_equal(ela_q90, ela_q50)
    
    def test_save_ela(self, sample_image_path):
        """save_ela should create a file on disk."""
        from src.forgery_detection.ela import save_ela
        
        output_path = sample_image_path.replace(".jpg", "_ela.jpg")
        try:
            save_ela(sample_image_path, output_path)
            assert os.path.exists(output_path)
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    def test_generate_ela_invalid_path(self):
        """ELA should raise error for non-existent file."""
        from src.forgery_detection.ela import generate_ela
        
        with pytest.raises((FileNotFoundError, Exception)):
            generate_ela("nonexistent_image.jpg")
    
    def test_generate_ela_with_png(self, sample_png_path):
        """ELA should handle PNG images (converts to JPEG internally)."""
        from src.forgery_detection.ela import generate_ela
        
        ela_image = generate_ela(sample_png_path)
        assert isinstance(ela_image, np.ndarray)
        assert ela_image.shape[0] > 0
        assert ela_image.shape[1] > 0
