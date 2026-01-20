import pytest
import torch
from models.uncertainty.methods import MonteCarloDropout, DeepEnsemble, ConformalPredictor
from models.base.architectures import BaseModel, MCDropoutModel


def test_mc_dropout():
    model = MCDropoutModel(
        input_dim=128,
        hidden_dims=[256, 128],
        output_dim=10
    )
    
    mc_dropout = MonteCarloDropout(model, n_samples=10)
    
    x = torch.randn(32, 128)
    mean, uncertainty = mc_dropout.predict(x)
    
    assert mean.shape == (32, 10)
    assert uncertainty.shape == (32,)


def test_deep_ensemble():
    models = [
        BaseModel(input_dim=128, hidden_dims=[256, 128], output_dim=10)
        for _ in range(3)
    ]
    
    ensemble = DeepEnsemble(models)
    
    x = torch.randn(32, 128)
    mean, uncertainty = ensemble.predict(x)
    
    assert mean.shape == (32, 10)
    assert uncertainty.shape == (32,)


def test_conformal_predictor():
    model = BaseModel(
        input_dim=128,
        hidden_dims=[256, 128],
        output_dim=10
    )
    
    conformal = ConformalPredictor(model, alpha=0.1)
    
    x_cal = torch.randn(100, 128)
    y_cal = torch.randn(100, 10)
    conformal.calibrate(x_cal, y_cal)
    
    x = torch.randn(32, 128)
    pred, uncertainty, intervals = conformal.predict(x)
    
    assert pred.shape == (32, 10)
    assert uncertainty.shape == (32,)
    assert intervals.shape == (32, 10, 2)
