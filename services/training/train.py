import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import MLFlowLogger
import mlflow
import yaml
import argparse
from pathlib import Path
import torch

from models.base.architectures import BaseModel, MCDropoutModel, DeepResNet
from services.training.lightning_module import LightningModel
from services.training.data_loader import create_dataloaders


def train_model(
    model_type: str,
    config_path: str = "config/model_config.yaml",
    data_path: str = "data/processed"
):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("uncertainty_models")
    
    with mlflow.start_run(run_name=f"{model_type}_training"):
        mlflow.log_params(config['model'])
        mlflow.log_params(config['training'])
        
        if model_type == "mc_dropout":
            model = MCDropoutModel(
                input_dim=config['model']['input_dim'],
                hidden_dims=config['model']['hidden_dims'],
                output_dim=config['model']['output_dim'],
                dropout_rate=config['uncertainty']['mc_dropout']['dropout_rate']
            )
        elif model_type == "resnet":
            model = DeepResNet(
                input_dim=config['model']['input_dim'],
                hidden_dim=256,
                output_dim=config['model']['output_dim'],
                n_blocks=4
            )
        else:
            model = BaseModel(
                input_dim=config['model']['input_dim'],
                hidden_dims=config['model']['hidden_dims'],
                output_dim=config['model']['output_dim'],
                dropout_rate=config['model']['dropout_rate']
            )
        
        lightning_model = LightningModel(
            model=model,
            learning_rate=config['training']['learning_rate']
        )
        
        train_loader, val_loader, test_loader = create_dataloaders(
            train_path=f"{data_path}/train.parquet",
            val_path=f"{data_path}/val.parquet",
            test_path=f"{data_path}/test.parquet",
            feature_cols=[f"feature_{i}" for i in range(config['model']['input_dim'])],
            target_col="target",
            batch_size=config['training']['batch_size'],
            num_workers=config['data']['num_workers']
        )
        
        checkpoint_callback = ModelCheckpoint(
            dirpath=f"models/checkpoints/{model_type}",
            filename="{epoch}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=3
        )
        
        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            patience=config['training']['early_stopping_patience'],
            mode="min"
        )
        
        lr_monitor = LearningRateMonitor(logging_interval='step')
        
        mlf_logger = MLFlowLogger(
            experiment_name="uncertainty_models",
            tracking_uri="http://localhost:5000"
        )
        
        trainer = pl.Trainer(
            max_epochs=config['training']['max_epochs'],
            callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
            logger=mlf_logger,
            gradient_clip_val=config['training']['gradient_clip_val'],
            accelerator="auto",
            devices=1,
            precision=16
        )
        
        trainer.fit(lightning_model, train_loader, val_loader)
        
        test_results = trainer.test(lightning_model, test_loader)
        mlflow.log_metrics(test_results[0])
        
        model_path = f"models/saved/{model_type}"
        Path(model_path).mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), f"{model_path}/model.pt")
        mlflow.pytorch.log_model(model, "model")
        
        return trainer, lightning_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default="base",
                       choices=["base", "mc_dropout", "resnet"])
    parser.add_argument("--config", type=str, default="config/model_config.yaml")
    parser.add_argument("--data", type=str, default="data/processed")
    
    args = parser.parse_args()
    
    train_model(args.method, args.config, args.data)
