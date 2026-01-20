import torch
import redis
import pickle
import hashlib
from typing import List, Dict, Optional
import numpy as np
from pathlib import Path

from models.base.architectures import BaseModel, MCDropoutModel
from models.uncertainty.methods import MonteCarloDropout, DeepEnsemble, ConformalPredictor
from models.meta.meta_model import ReliabilityPredictor


class ModelRegistry:
    def __init__(
        self,
        models_dir: str = "models/saved",
        redis_host: str = "localhost",
        redis_port: int = 6379,
        cache_ttl: int = 3600
    ):
        self.models_dir = Path(models_dir)
        self.models: Dict[str, torch.nn.Module] = {}
        self.uncertainty_methods: Dict[str, any] = {}
        self.meta_model: Optional[ReliabilityPredictor] = None
        
        self.redis_client = redis.Redis(
            host=redis_host,
            port=redis_port,
            decode_responses=False
        )
        self.cache_ttl = cache_ttl
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def load_model(self, model_type: str, config: dict):
        model_path = self.models_dir / model_type / "model.pt"
        
        if model_type == "mc_dropout":
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            model = MCDropoutModel(
                input_dim=config['input_dim'],
                hidden_dims=config['hidden_dims'],
                output_dim=config['output_dim'],
                dropout_rate=config.get('dropout_rate', 0.3)
            )
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.to(self.device)
            model.eval()
            
            self.models[model_type] = model
            self.uncertainty_methods['mc_dropout'] = MonteCarloDropout(model, n_samples=50)
        
        elif model_type == "ensemble":
            ensemble_models = []
            for i in range(5):
                model = BaseModel(
                    input_dim=config['input_dim'],
                    hidden_dims=config['hidden_dims'],
                    output_dim=config['output_dim']
                )
                ensemble_path = self.models_dir / f"ensemble_{i}" / "model.pt"
                if ensemble_path.exists():
                    model.load_state_dict(torch.load(ensemble_path, map_location=self.device))
                    model.to(self.device)
                    model.eval()
                    ensemble_models.append(model)
            
            if ensemble_models:
                self.uncertainty_methods['ensemble'] = DeepEnsemble(ensemble_models)
            else:
                raise FileNotFoundError(f"No ensemble models found in {self.models_dir}")
        
        elif model_type == "conformal":
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            model = BaseModel(
                input_dim=config['input_dim'],
                hidden_dims=config['hidden_dims'],
                output_dim=config['output_dim']
            )
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.to(self.device)
            model.eval()
            
            self.models[model_type] = model
            self.uncertainty_methods['conformal'] = ConformalPredictor(model, alpha=0.1)
    
    def load_meta_model(self, config: dict):
        meta_path = self.models_dir / "meta" / "model.pt"
        
        if meta_path.exists():
            self.meta_model = ReliabilityPredictor(
                feature_dim=config['input_dim'],
                prediction_dim=config['output_dim']
            )
            self.meta_model.load_state_dict(torch.load(meta_path, map_location=self.device))
            self.meta_model.to(self.device)
            self.meta_model.eval()
    
    def predict(
        self,
        features: List[float],
        method: str = "ensemble",
        return_uncertainty: bool = True
    ) -> dict:
        # Use hashlib for consistent hashing across Python sessions
        features_bytes = str(features).encode('utf-8')
        features_hash = hashlib.md5(features_bytes).hexdigest()
        cache_key = f"pred:{method}:{features_hash}"
        
        try:
            cached = self.redis_client.get(cache_key)
            if cached:
                return pickle.loads(cached)
        except redis.ConnectionError:
            pass  # Continue without cache if Redis is unavailable
        
        x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        result = {}
        
        if method in self.uncertainty_methods and return_uncertainty:
            uncertainty_method = self.uncertainty_methods[method]
            
            if method == "conformal":
                pred, uncertainty, intervals = uncertainty_method.predict(x)
                pred_list = pred.cpu().numpy().squeeze(0).tolist()
                result = {
                    'prediction': pred_list if isinstance(pred_list, list) else [pred_list],
                    'uncertainty': float(uncertainty.mean().item()),
                    'intervals': intervals.cpu().numpy().squeeze(0).tolist()
                }
            else:
                pred, uncertainty = uncertainty_method.predict(x)
                pred_list = pred.cpu().numpy().squeeze(0).tolist()
                result = {
                    'prediction': pred_list if isinstance(pred_list, list) else [pred_list],
                    'uncertainty': float(uncertainty.mean().item())
                }
        elif method in self.models:
            with torch.no_grad():
                pred = self.models[method](x)
            pred_list = pred.cpu().numpy().squeeze(0).tolist()
            result = {
                'prediction': pred_list if isinstance(pred_list, list) else [pred_list],
                'uncertainty': 0.0
            }
        else:
            raise ValueError(f"Model method '{method}' not found. Available methods: {list(self.uncertainty_methods.keys()) + list(self.models.keys())}")
        
        if self.meta_model and return_uncertainty:
            with torch.no_grad():
                # Ensure proper tensor shapes with batch dimension
                pred_list = result['prediction']
                pred_tensor = torch.tensor([pred_list], dtype=torch.float32).to(self.device)
                
                # Meta model expects uncertainties with shape (batch, prediction_dim)
                # Expand the scalar uncertainty to match prediction dimensions
                pred_dim = len(pred_list)
                unc_tensor = torch.full((1, pred_dim), result['uncertainty'], dtype=torch.float32).to(self.device)
                
                meta_output = self.meta_model(x, pred_tensor, unc_tensor)
                result['meta_reliability'] = float(meta_output['reliability'].item())
                result['meta_confidence'] = float(meta_output['confidence'].item())
        
        try:
            self.redis_client.setex(cache_key, self.cache_ttl, pickle.dumps(result))
        except redis.ConnectionError:
            pass  # Continue without caching if Redis is unavailable
        
        return result
    
    def predict_batch(
        self,
        features_batch: List[List[float]],
        method: str = "ensemble",
        return_uncertainty: bool = True
    ) -> List[dict]:
        return [self.predict(features, method, return_uncertainty) for features in features_batch]
    
    def get_loaded_models(self) -> List[str]:
        return list(self.models.keys()) + list(self.uncertainty_methods.keys())
