import torch
import torch.nn as nn
from typing import List, Dict


class MetaLearner(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_uncertainty_methods: int = 3,
        hidden_dims: List[int] = [128, 64]
    ):
        super().__init__()
        
        total_input_dim = input_dim + n_uncertainty_methods
        
        layers = []
        prev_dim = total_input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(
        self,
        x: torch.Tensor,
        uncertainties: torch.Tensor
    ) -> torch.Tensor:
        combined = torch.cat([x, uncertainties], dim=-1)
        return self.network(combined)


class ReliabilityPredictor(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        prediction_dim: int,
        hidden_dims: List[int] = [256, 128, 64]
    ):
        super().__init__()
        
        input_dim = feature_dim + prediction_dim * 2
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        self.reliability_head = nn.Sequential(
            nn.Linear(prev_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        self.confidence_head = nn.Sequential(
            nn.Linear(prev_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        features: torch.Tensor,
        predictions: torch.Tensor,
        uncertainties: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        combined = torch.cat([features, predictions, uncertainties], dim=-1)
        
        extracted = self.feature_extractor(combined)
        
        reliability = self.reliability_head(extracted)
        confidence = self.confidence_head(extracted)
        
        return {
            'reliability': reliability.squeeze(-1),
            'confidence': confidence.squeeze(-1)
        }
