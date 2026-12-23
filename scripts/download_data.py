"""
DocuGuard AI - Dataset Download Script
========================================

Automates downloading of all required datasets.
Run: python scripts/download_data.py

Datasets downloaded:
1. CASIA v2.0 (Forgery Detection) — from Kaggle
2. ICDAR 2019 SROIE (Invoice OCR) — from Hugging Face
3. Financial Transaction Dataset (Expense Categorization) — from Kaggle
"""

import os
import sys
import shutil
import zipfile
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_casia_dataset():
    """
    Download CASIA v2.0 dataset from Kaggle.
    
    Requires: pip install kaggle
    Setup: Place your kaggle.json API key in ~/.kaggle/
    """
    output_dir = DATA_DIR / "CASIA2"
    
    if output_dir.exists() and any(output_dir.iterdir()):
        logger.info("✅ CASIA v2.0 already downloaded. Skipping.")
        return
    
    logger.info("📥 Downloading CASIA v2.0 from Kaggle...")
    
    try:
        import kaggle
        
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            "sophatvathana/casia-dataset",
            path=str(DATA_DIR),
            unzip=True,
        )
        
        # Rename/organize if needed
        logger.info(f"✅ CASIA v2.0 downloaded to {output_dir}")
    
    except ImportError:
        logger.warning(
            "❌ Kaggle library not installed. Install with: pip install kaggle\n"
            "   Then place your API key at ~/.kaggle/kaggle.json\n"
            "   Or download manually from: "
            "https://www.kaggle.com/datasets/sophatvathana/casia-dataset"
        )
    except Exception as e:
        logger.error(f"❌ Failed to download CASIA: {e}")
        logger.info(
            "   Manual download: https://www.kaggle.com/datasets/sophatvathana/casia-dataset\n"
            f"   Extract to: {output_dir}"
        )


def download_sroie_dataset():
    """
    Download ICDAR 2019 SROIE dataset from Hugging Face.
    """
    output_dir = DATA_DIR / "SROIE"
    
    if output_dir.exists() and any(output_dir.iterdir()):
        logger.info("✅ SROIE already downloaded. Skipping.")
        return
    
    logger.info("📥 Downloading SROIE from Hugging Face...")
    
    try:
        from datasets import load_dataset
        
        dataset = load_dataset("rth/sroie-2019-v2")
        
        # Save images locally
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for split in ['train', 'test']:
            if split in dataset:
                split_dir = output_dir / split / "img"
                split_dir.mkdir(parents=True, exist_ok=True)
                
                for idx, example in enumerate(dataset[split]):
                    if 'image' in example:
                        img = example['image']
                        img.save(split_dir / f"receipt_{idx:04d}.png")
        
        logger.info(f"✅ SROIE downloaded to {output_dir}")
    
    except ImportError:
        logger.warning(
            "❌ HuggingFace datasets not installed.\n"
            "   Install with: pip install datasets\n"
            "   Or download from Kaggle: "
            "https://www.kaggle.com/datasets/urbikn/sroie-datasetv2"
        )
    except Exception as e:
        logger.error(f"❌ Failed to download SROIE: {e}")


def download_financial_dataset():
    """
    Download Financial Transaction Description Dataset from Kaggle.
    """
    output_dir = DATA_DIR / "financial"
    
    if output_dir.exists() and any(output_dir.iterdir()):
        logger.info("✅ Financial dataset already downloaded. Skipping.")
        return
    
    logger.info("📥 Downloading Financial Transaction dataset from Kaggle...")
    
    try:
        import kaggle
        
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            "anmolkumar/financial-transaction-description-dataset",
            path=str(output_dir),
            unzip=True,
        )
        
        logger.info(f"✅ Financial dataset downloaded to {output_dir}")
    
    except ImportError:
        logger.warning(
            "❌ Kaggle library not installed. Install with: pip install kaggle\n"
            "   Or download manually from: "
            "https://www.kaggle.com/datasets/anmolkumar/"
            "financial-transaction-description-dataset"
        )
    except Exception as e:
        logger.error(f"❌ Failed to download Financial dataset: {e}")
        logger.info(
            f"   Manual download and extract to: {output_dir}"
        )


def main():
    """Download all datasets."""
    logger.info("=" * 60)
    logger.info("DocuGuard AI - Dataset Downloader")
    logger.info("=" * 60)
    
    # Create data directory
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download each dataset
    download_casia_dataset()
    print()
    download_sroie_dataset()
    print()
    download_financial_dataset()
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("Download complete! Check data/raw/ for downloaded files.")
    logger.info("See data/README.md for expected folder structure.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
