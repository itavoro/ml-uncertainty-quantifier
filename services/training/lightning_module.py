import pytorch_lightning as pl
import torch
import torch.nn as nn
from typing import Dict, Any
from models.base.architectures import BaseModel, MCDropoutModel, DeepResNet
from models.meta.meta_model import ReliabilityPredictor
import mlflow


class LightningModel(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        loss_fn: nn.Module = nn.MSELoss()
    ):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.loss_fn = loss_fn
        self.save_hyperparameters(ignore=['model', 'loss_fn'])
    
    def forward(self, x):
        return self.model(x)
    
    def _safe_log_mlflow(self, metrics: dict, step: int):
        """Safely log metrics to MLflow if there's an active run."""
        try:
            if mlflow.active_run():
                mlflow.log_metrics(metrics, step=step)
        except Exception:
            pass  # Silently ignore MLflow logging errors
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        
        self.log('train_loss', loss, prog_bar=True)
        self._safe_log_mlflow({"train_loss": loss.item()}, step=self.global_step)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        
        self.log('val_loss', loss, prog_bar=True)
        self._safe_log_mlflow({"val_loss": loss.item()}, step=self.global_step)
        
        return loss
    
    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        
        self.log('test_loss', loss)
        
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss'
            }
        }


class MetaLearningModel(pl.LightningModule):
    def __init__(
        self,
        model: ReliabilityPredictor,
        learning_rate: float = 1e-3
    ):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.bce_loss = nn.BCELoss()
        self.save_hyperparameters(ignore=['model'])
    
    def _safe_log_mlflow(self, metrics: dict, step: int):
        """Safely log metrics to MLflow if there's an active run."""
        try:
            if mlflow.active_run():
                mlflow.log_metrics(metrics, step=step)
        except Exception:
            pass  # Silently ignore MLflow logging errors
    
    def forward(self, features, predictions, uncertainties):
        return self.model(features, predictions, uncertainties)
    
    def training_step(self, batch, batch_idx):
        features, predictions, uncertainties, labels = batch
        
        outputs = self(features, predictions, uncertainties)
        
        reliability_loss = self.bce_loss(outputs['reliability'], labels)
        confidence_loss = self.bce_loss(outputs['confidence'], labels)
        
        loss = reliability_loss + 0.5 * confidence_loss
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_reliability_loss', reliability_loss)
        self.log('train_confidence_loss', confidence_loss)
        
        self._safe_log_mlflow({
            "train_loss": loss.item(),
            "train_reliability_loss": reliability_loss.item(),
            "train_confidence_loss": confidence_loss.item()
        }, step=self.global_step)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        features, predictions, uncertainties, labels = batch
        
        outputs = self(features, predictions, uncertainties)
        
        reliability_loss = self.bce_loss(outputs['reliability'], labels)
        confidence_loss = self.bce_loss(outputs['confidence'], labels)
        
        loss = reliability_loss + 0.5 * confidence_loss
        
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_reliability_loss', reliability_loss)
        self.log('val_confidence_loss', confidence_loss)
        
        self._safe_log_mlflow({
            "val_loss": loss.item(),
            "val_reliability_loss": reliability_loss.item(),
            "val_confidence_loss": confidence_loss.item()
        }, step=self.global_step)
        
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=100,
            eta_min=1e-6
        )
        
        return [optimizer], [scheduler]
