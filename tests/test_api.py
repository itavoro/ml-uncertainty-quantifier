import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from datetime import datetime
from services.api.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'healthy'
    assert 'uptime_seconds' in data


def test_predict_endpoint():
    """Test predict endpoint with mocked model registry."""
    mock_result = {
        'prediction': [0.5, 0.3, 0.2],
        'uncertainty': 0.1,
        'meta_reliability': 0.95,
        'meta_confidence': 0.9
    }
    
    with patch('services.api.main.model_registry') as mock_registry:
        mock_registry.predict.return_value = mock_result
        
        payload = {
            "features": [0.5] * 128,
            "return_uncertainty": True,
            "model_type": "ensemble"
        }
        
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert 'prediction' in data
        assert 'latency_ms' in data


def test_batch_predict_endpoint():
    """Test batch predict endpoint with mocked model registry."""
    mock_result = {
        'prediction': [0.5, 0.3, 0.2],
        'uncertainty': 0.1,
        'meta_reliability': 0.95,
        'meta_confidence': 0.9
    }
    
    with patch('services.api.main.model_registry') as mock_registry:
        mock_registry.predict_batch.return_value = [mock_result] * 10
        
        payload = {
            "features_batch": [[0.5] * 128 for _ in range(10)],
            "return_uncertainty": True,
            "model_type": "ensemble"
        }
        
        response = client.post("/predict_batch", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert 'predictions' in data
        assert len(data['predictions']) == 10
