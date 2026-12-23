"""
DocuGuard AI - Intelligent Document Fraud Detection & Expense Analysis
=====================================================================

A comprehensive ML + DL system that combines:
- Document forgery detection using ELA + CNN (ResNet50)
- Invoice OCR using PaddleOCR
- Expense categorization using TF-IDF + XGBoost
- Anomaly detection using Isolation Forest

Author: Sanidhyaasati
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Sanidhyaasati"

from src.config import load_config, get_config
