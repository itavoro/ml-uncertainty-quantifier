import pytest
import torch
from models.base.architectures import BaseModel, MCDropoutModel, DeepResNet


def test_base_model():
    model = BaseModel(
        input_dim=128,
        hidden_dims=[256, 128],
        output_dim=10
    )
    
    x = torch.randn(32, 128)
    output = model(x)
    
    assert output.shape == (32, 10)


def test_mc_dropout_model():
    model = MCDropoutModel(
        input_dim=128,
        hidden_dims=[256, 128],
        output_dim=10
    )
    
    x = torch.randn(32, 128)
    output = model(x, n_samples=10)
    
    assert output.shape == (10, 32, 10)


def test_resnet_model():
    model = DeepResNet(
        input_dim=128,
        hidden_dim=256,
        output_dim=10,
        n_blocks=4
    )
    
    x = torch.randn(32, 128)
    output = model(x)
    
    assert output.shape == (32, 10)
