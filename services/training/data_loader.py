import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Tuple, Optional


class UncertaintyDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        feature_cols: list,
        target_col: str,
        transform: Optional[callable] = None
    ):
        self.data = pd.read_parquet(data_path)
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.data.iloc[idx][self.feature_cols].values.astype(np.float32)
        target_data = self.data.iloc[idx][self.target_col]
        
        # Handle both scalar and array targets
        if isinstance(target_data, (np.ndarray, list)):
            target = np.array(target_data, dtype=np.float32)
        else:
            target = np.array([target_data], dtype=np.float32)
        
        if self.transform:
            features = self.transform(features)
        
        return torch.from_numpy(features), torch.from_numpy(target).squeeze()


class MetaLearningDataset(Dataset):
    def __init__(
        self,
        features_path: str,
        predictions_path: str,
        uncertainties_path: str,
        labels_path: str
    ):
        self.features = pd.read_parquet(features_path)
        self.predictions = pd.read_parquet(predictions_path)
        self.uncertainties = pd.read_parquet(uncertainties_path)
        self.labels = pd.read_parquet(labels_path)
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = torch.from_numpy(self.features.iloc[idx].values.astype(np.float32))
        predictions = torch.from_numpy(self.predictions.iloc[idx].values.astype(np.float32))
        uncertainties = torch.from_numpy(self.uncertainties.iloc[idx].values.astype(np.float32))
        label = torch.tensor(self.labels.iloc[idx].values[0], dtype=torch.float32)
        
        return features, predictions, uncertainties, label


def create_dataloaders(
    train_path: str,
    val_path: str,
    test_path: str,
    feature_cols: list,
    target_col: str,
    batch_size: int = 256,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    
    train_dataset = UncertaintyDataset(train_path, feature_cols, target_col)
    val_dataset = UncertaintyDataset(val_path, feature_cols, target_col)
    test_dataset = UncertaintyDataset(test_path, feature_cols, target_col)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
