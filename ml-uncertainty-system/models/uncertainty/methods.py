from typing import Tuple, List, Optional
import torch
import torch.nn as nn
import numpy as np
from models.base.architectures import MCDropoutModel, BaseModel


class MonteCarloDropout:
    def __init__(self, model: MCDropoutModel, n_samples: int = 50):
        self.model = model
        self.n_samples = n_samples
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        
        with torch.no_grad():
            predictions = self.model(x, n_samples=self.n_samples)
        
        mean = predictions.mean(dim=0)
        uncertainty = predictions.std(dim=0).mean(dim=-1)
        
        return mean, uncertainty


class DeepEnsemble:
    def __init__(self, models: List[BaseModel]):
        self.models = models
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        predictions = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model(x)
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        mean = predictions.mean(dim=0)
        uncertainty = predictions.std(dim=0).mean(dim=-1)
        
        return mean, uncertainty


class ConformalPredictor:
    def __init__(self, model: BaseModel, alpha: float = 0.1):
        self.model = model
        self.alpha = alpha
        self.calibration_scores = None
    
    def calibrate(self, x_cal: torch.Tensor, y_cal: torch.Tensor):
        self.model.eval()
        
        with torch.no_grad():
            predictions = self.model(x_cal)
            residuals = torch.abs(predictions - y_cal)
            self.calibration_scores = residuals.flatten()
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.model.eval()
        
        with torch.no_grad():
            predictions = self.model(x)
        
        if self.calibration_scores is not None:
            n = len(self.calibration_scores)
            # Clamp quantile value to valid range [0, 1] to handle small calibration sets
            quantile_level = min(1.0, (1 - self.alpha) * (n + 1) / n)
            q = torch.quantile(
                self.calibration_scores,
                quantile_level
            )
            
            lower = predictions - q
            upper = predictions + q
            uncertainty = (upper - lower).mean(dim=-1)
        else:
            # Ensure tensors are on the same device as predictions
            lower = predictions
            upper = predictions
            uncertainty = torch.zeros(predictions.shape[0], device=predictions.device)
        
        return predictions, uncertainty, torch.stack([lower, upper], dim=-1)


class UncertaintyEnsemble:
    def __init__(
        self,
        mc_dropout: Optional[MonteCarloDropout] = None,
        deep_ensemble: Optional[DeepEnsemble] = None,
        conformal: Optional[ConformalPredictor] = None
    ):
        self.mc_dropout = mc_dropout
        self.deep_ensemble = deep_ensemble
        self.conformal = conformal
    
    def predict(self, x: torch.Tensor) -> dict:
        results = {}
        
        if self.mc_dropout:
            mean, uncertainty = self.mc_dropout.predict(x)
            results['mc_dropout'] = {
                'prediction': mean,
                'uncertainty': uncertainty
            }
        
        if self.deep_ensemble:
            mean, uncertainty = self.deep_ensemble.predict(x)
            results['ensemble'] = {
                'prediction': mean,
                'uncertainty': uncertainty
            }
        
        if self.conformal:
            pred, uncertainty, intervals = self.conformal.predict(x)
            results['conformal'] = {
                'prediction': pred,
                'uncertainty': uncertainty,
                'intervals': intervals
            }
        
        return results
