import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from pathlib import Path
import os


def generate_classification_data(
    n_samples: int = 100000,
    n_features: int = 128,
    n_classes: int = 10,
    output_dir: str = "data/raw"
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_classes=n_classes,
        n_informative=int(n_features * 0.7),
        n_redundant=int(n_features * 0.2),
        random_state=42
    )
    
    feature_cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_cols)
    df['target'] = y
    df['timestamp'] = pd.date_range(start='2024-01-01', periods=n_samples, freq='1min')
    
    df.to_parquet(f"{output_dir}/data.parquet")
    
    print(f"Generated {n_samples} samples with {n_features} features")
    return df


def generate_regression_data(
    n_samples: int = 100000,
    n_features: int = 128,
    output_dir: str = "data/raw"
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=int(n_features * 0.7),
        noise=10.0,
        random_state=42
    )
    
    feature_cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_cols)
    df['target'] = y
    df['timestamp'] = pd.date_range(start='2024-01-01', periods=n_samples, freq='1min')
    
    df.to_parquet(f"{output_dir}/data.parquet")
    
    print(f"Generated {n_samples} samples with {n_features} features")
    return df


def split_data(
    input_path: str = "data/raw/data.parquet",
    output_dir: str = "data/processed",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    df = pd.read_parquet(input_path)
    
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_df = df[:train_end]
    val_df = df[train_end:val_end]
    test_df = df[val_end:]
    
    train_df.to_parquet(f"{output_dir}/train.parquet")
    val_df.to_parquet(f"{output_dir}/val.parquet")
    test_df.to_parquet(f"{output_dir}/test.parquet")
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


if __name__ == "__main__":
    print("Generating dataset...")
    generate_classification_data(n_samples=100000, n_features=128)
    
    print("Splitting dataset...")
    split_data()
    
    print("Dataset generation complete")
