"""
Tests for the anomaly detection module.
Run with: pytest tests/test_anomaly.py -v
"""

import numpy as np
import pytest


@pytest.fixture
def normal_data():
    """Generate synthetic normal transaction data."""
    np.random.seed(42)
    # Normal transactions: amount ~50-200, frequency ~1-5/week
    n_samples = 200
    amounts = np.random.normal(100, 30, n_samples).clip(10, 300)
    frequencies = np.random.poisson(3, n_samples).clip(1, 10)
    day_of_week = np.random.randint(0, 7, n_samples)
    
    return np.column_stack([amounts, frequencies, day_of_week])


@pytest.fixture
def anomalous_data():
    """Generate synthetic anomalous transaction data."""
    return np.array([
        [5000.0, 1, 6],   # Very high amount
        [0.01, 20, 0],    # Extremely low amount, very high frequency
        [999.0, 15, 3],   # High amount + high frequency
    ])


class TestAnomalyDetector:
    """Tests for Isolation Forest-based anomaly detection."""
    
    def test_init(self):
        """Detector should initialize with default parameters."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector()
        assert detector is not None
        assert detector.contamination == 0.05
    
    def test_init_custom_params(self):
        """Detector should accept custom parameters."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector(
            contamination=0.1,
            n_estimators=100,
            random_state=0,
        )
        assert detector.contamination == 0.1
        assert detector.n_estimators == 100
    
    def test_fit(self, normal_data):
        """fit() should train the model without errors."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector()
        
        result = detector.fit(
            normal_data,
            feature_names=["amount", "frequency", "day_of_week"],
        )
        
        # Should return self for method chaining
        assert result is detector
        assert detector._is_fitted
    
    def test_predict_single(self, normal_data):
        """predict() should handle single sample input."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector()
        detector.fit(normal_data, feature_names=["amount", "freq", "day"])
        
        # Predict on a normal-looking transaction
        result = detector.predict(np.array([[100.0, 3, 2]]))
        
        assert isinstance(result, dict)
        assert 'is_anomaly' in result
        assert 'anomaly_score' in result
        assert 'reasons' in result
        assert isinstance(result['is_anomaly'], bool)
        assert isinstance(result['anomaly_score'], float)
    
    def test_predict_detects_anomaly(self, normal_data, anomalous_data):
        """Detector should flag obviously anomalous transactions."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector(contamination=0.05)
        detector.fit(normal_data, feature_names=["amount", "freq", "day"])
        
        # Very high amount should be flagged
        result = detector.predict(np.array([[5000.0, 1, 6]]))
        assert result['is_anomaly'] is True
        assert len(result['reasons']) > 0
    
    def test_predict_normal_transaction(self, normal_data):
        """Normal transactions should NOT be flagged."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector(contamination=0.05)
        detector.fit(normal_data, feature_names=["amount", "freq", "day"])
        
        # Average transaction should be normal
        result = detector.predict(np.array([[100.0, 3, 3]]))
        assert result['is_anomaly'] is False
    
    def test_predict_batch(self, normal_data, anomalous_data):
        """predict_batch() should handle multiple transactions."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector()
        detector.fit(normal_data)
        
        results = detector.predict_batch(anomalous_data)
        
        assert isinstance(results, list)
        assert len(results) == anomalous_data.shape[0]
        for r in results:
            assert 'is_anomaly' in r
            assert 'anomaly_score' in r
    
    def test_predict_without_fit(self):
        """predict() should handle gracefully when model is not fitted."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector()
        
        result = detector.predict(np.array([[100.0, 3, 2]]))
        assert result['is_anomaly'] is False
        assert len(result['reasons']) > 0
    
    def test_anomaly_reasons_are_readable(self, normal_data):
        """Anomaly reasons should be human-readable strings."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector()
        detector.fit(normal_data, feature_names=["amount", "frequency", "day"])
        
        result = detector.predict(np.array([[5000.0, 1, 6]]))
        
        if result['is_anomaly']:
            for reason in result['reasons']:
                assert isinstance(reason, str)
                assert len(reason) > 10  # Should be descriptive
    
    def test_evaluate(self, normal_data):
        """evaluate() should return precision/recall/F1."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        detector = AnomalyDetector()
        detector.fit(normal_data)
        
        # Create labels: mostly 0 (normal), a few 1 (anomaly)
        y_true = np.zeros(normal_data.shape[0])
        y_true[-5:] = 1  # Last 5 are anomalies
        
        metrics = detector.evaluate(normal_data, y_true)
        
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 0.0 <= metrics['precision'] <= 1.0
    
    def test_save_and_load(self, normal_data, tmp_path):
        """Model should be saveable and loadable."""
        from src.expense_analysis.anomaly_detector import AnomalyDetector
        
        # Train and save
        detector = AnomalyDetector()
        detector.fit(normal_data, feature_names=["a", "b", "c"])
        detector.save_model(str(tmp_path))
        
        # Load into new instance
        detector2 = AnomalyDetector()
        detector2.load_model(str(tmp_path))
        
        assert detector2._is_fitted
        
        # Predictions should match
        test_sample = np.array([[100.0, 3, 2]])
        r1 = detector.predict(test_sample)
        r2 = detector2.predict(test_sample)
        
        assert r1['is_anomaly'] == r2['is_anomaly']


class TestAutoencoder:
    """Tests for the Autoencoder-based anomaly detector."""
    
    def test_init(self):
        """Autoencoder should initialize."""
        from src.expense_analysis.anomaly_detector import AutoencoderDetector
        ae = AutoencoderDetector(input_dim=3)
        assert ae is not None
    
    def test_fit(self, normal_data):
        """Autoencoder should train without errors."""
        from src.expense_analysis.anomaly_detector import AutoencoderDetector
        ae = AutoencoderDetector(input_dim=normal_data.shape[1])
        ae.fit(normal_data, epochs=5, verbose=False)
        
        assert ae._is_fitted
        assert ae.threshold is not None
    
    def test_predict(self, normal_data):
        """Autoencoder should make predictions after training."""
        from src.expense_analysis.anomaly_detector import AutoencoderDetector
        ae = AutoencoderDetector(input_dim=normal_data.shape[1])
        ae.fit(normal_data, epochs=5, verbose=False)
        
        result = ae.predict(np.array([[100.0, 3, 2]]))
        assert 'is_anomaly' in result
        assert 'anomaly_score' in result
