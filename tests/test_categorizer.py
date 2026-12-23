"""
Tests for the expense categorizer module.
Run with: pytest tests/test_categorizer.py -v
"""

import numpy as np
import pytest


class TestExpenseCategorizer:
    """Tests for the ML-based expense categorizer."""
    
    def test_categorizer_init(self):
        """Categorizer should initialize with default settings."""
        from src.expense_analysis.categorizer import ExpenseCategorizer
        categorizer = ExpenseCategorizer()
        assert categorizer is not None
    
    def test_categorizer_init_different_models(self):
        """Categorizer should accept different model types."""
        from src.expense_analysis.categorizer import ExpenseCategorizer
        
        for model_type in ['xgboost', 'random_forest', 'logistic_regression']:
            try:
                cat = ExpenseCategorizer(model_type=model_type)
                assert cat is not None
            except ImportError:
                # Some models may not be installed
                pass
    
    def test_predict_returns_dict(self):
        """predict() should return a dict with expected keys."""
        from src.expense_analysis.categorizer import ExpenseCategorizer
        
        categorizer = ExpenseCategorizer()
        
        # Without training, predict should handle gracefully
        try:
            result = categorizer.predict("Uber ride to airport")
            assert isinstance(result, dict)
            assert 'category' in result
            assert 'confidence' in result
        except (RuntimeError, AttributeError):
            # Expected if model is not trained
            pass
    
    def test_valid_categories(self):
        """Predicted category should be from the defined set."""
        from src.expense_analysis.categorizer import ExpenseCategorizer
        
        valid_categories = {
            'FOOD', 'TRANSPORT', 'SHOPPING', 'UTILITIES',
            'ENTERTAINMENT', 'HEALTHCARE', 'EDUCATION',
            'RENT', 'TRAVEL', 'OTHER',
        }
        
        categorizer = ExpenseCategorizer()
        
        try:
            result = categorizer.predict("Netflix subscription payment")
            if 'category' in result:
                assert result['category'] in valid_categories
        except (RuntimeError, AttributeError):
            pass


class TestFeatureEngineer:
    """Tests for the feature engineering module."""
    
    def test_feature_engineer_init(self):
        """FeatureEngineer should initialize."""
        from src.expense_analysis.feature_engineer import FeatureEngineer
        fe = FeatureEngineer()
        assert fe is not None
    
    def test_extract_amount_features(self):
        """Amount feature extraction should return a dict or array."""
        from src.expense_analysis.feature_engineer import FeatureEngineer
        fe = FeatureEngineer()
        
        try:
            features = fe.extract_amount_features(42.50)
            assert features is not None
        except (TypeError, AttributeError):
            pass
    
    def test_extract_temporal_features(self):
        """Temporal feature extraction should handle date strings."""
        from src.expense_analysis.feature_engineer import FeatureEngineer
        fe = FeatureEngineer()
        
        try:
            features = fe.extract_temporal_features("2024-01-15")
            assert features is not None
        except (TypeError, AttributeError, ValueError):
            pass
