"""
DocuGuard AI - Configuration Manager
=====================================

Loads YAML configuration files and provides easy access to settings.
All hyperparameters, paths, and settings should be defined in YAML
config files (configs/) instead of being hardcoded in source files.

Usage:
    from src.config import load_config, get_config
    
    # Load config (do this once at startup)
    config = load_config()
    
    # Access settings
    lr = config['forgery_detection']['learning_rate']
    engine = config['ocr']['engine']
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ============================================================
# Project Paths
# ============================================================
# Automatically detect project root (parent of src/)
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Standard directory paths
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# ============================================================
# Global Config Cache
# ============================================================
_config_cache: Optional[Dict[str, Any]] = None


def load_config(
    model_config_path: Optional[str] = None,
    api_config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load and merge all YAML configuration files.
    
    Loads model_config.yaml and api_config.yaml from the configs/
    directory and merges them into a single dictionary.
    
    Args:
        model_config_path: Override path for model config file.
                          Defaults to configs/model_config.yaml
        api_config_path: Override path for API config file.
                        Defaults to configs/api_config.yaml
    
    Returns:
        Dict containing all configuration settings.
    
    Example:
        >>> config = load_config()
        >>> config['forgery_detection']['backbone']
        'resnet50'
        >>> config['ocr']['engine']
        'paddleocr'
    """
    global _config_cache
    
    # Use default paths if not provided
    if model_config_path is None:
        model_config_path = CONFIGS_DIR / "model_config.yaml"
    if api_config_path is None:
        api_config_path = CONFIGS_DIR / "api_config.yaml"
    
    config = {}
    
    # Load model config
    model_config_path = Path(model_config_path)
    if model_config_path.exists():
        with open(model_config_path, 'r') as f:
            model_config = yaml.safe_load(f)
            if model_config:
                config.update(model_config)
        logger.info(f"Loaded model config from {model_config_path}")
    else:
        logger.warning(
            f"Model config not found at {model_config_path}. "
            "Using default settings."
        )
    
    # Load API config
    api_config_path = Path(api_config_path)
    if api_config_path.exists():
        with open(api_config_path, 'r') as f:
            api_config = yaml.safe_load(f)
            if api_config:
                config.update(api_config)
        logger.info(f"Loaded API config from {api_config_path}")
    else:
        logger.warning(
            f"API config not found at {api_config_path}. "
            "Using default settings."
        )
    
    # Cache the config for quick access
    _config_cache = config
    
    return config


def get_config() -> Dict[str, Any]:
    """
    Get the cached configuration. Loads from files if not cached.
    
    Returns:
        Dict containing all configuration settings.
    
    Raises:
        RuntimeError: If config files cannot be loaded.
    """
    global _config_cache
    
    if _config_cache is None:
        _config_cache = load_config()
    
    return _config_cache


def get_device() -> str:
    """
    Determine the best available compute device.
    
    Checks config for device preference, falls back to auto-detection.
    Order of preference: CUDA GPU > CPU
    
    Returns:
        'cuda' if GPU is available and configured, 'cpu' otherwise.
    
    Example:
        >>> device = get_device()
        >>> model = model.to(device)
    """
    import torch
    
    config = get_config()
    device_config = config.get('general', {}).get('device', 'auto')
    
    if device_config == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = device_config
    
    # Validate CUDA availability
    if device == 'cuda' and not torch.cuda.is_available():
        logger.warning(
            "CUDA device requested but not available. "
            "Falling back to CPU. For GPU training, use Google Colab."
        )
        device = 'cpu'
    
    logger.info(f"Using device: {device}")
    return device


def setup_logging(level: Optional[str] = None) -> None:
    """
    Configure logging for the entire project.
    
    Sets up formatted logging with the level specified in config
    or overridden by the level parameter.
    
    Args:
        level: Override log level. Options: DEBUG, INFO, WARNING, ERROR.
              If None, reads from config['general']['log_level'].
    """
    config = get_config()
    
    if level is None:
        level = config.get('general', {}).get('log_level', 'INFO')
    
    # Create logs directory if it doesn't exist
    LOGS_DIR.mkdir(exist_ok=True)
    
    # Configure logging format
    log_format = (
        "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
    )
    date_format = "%Y-%m-%d %H:%M:%S"
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        datefmt=date_format,
        handlers=[
            logging.StreamHandler(),  # Console output
            logging.FileHandler(      # File output
                LOGS_DIR / "docuguard.log",
                mode='a',
                encoding='utf-8',
            ),
        ],
    )
    
    logger.info(f"Logging configured at {level} level")


def set_seed(seed: Optional[int] = None) -> None:
    """
    Set random seed for reproducibility across all libraries.
    
    Sets seeds for: Python random, NumPy, PyTorch (CPU & CUDA).
    
    Args:
        seed: Random seed value. If None, reads from config.
    """
    import random
    import numpy as np
    import torch
    
    config = get_config()
    
    if seed is None:
        seed = config.get('general', {}).get('random_seed', 42)
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU
        # These settings ensure reproducibility but may slow training
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    logger.info(f"Random seed set to {seed}")
