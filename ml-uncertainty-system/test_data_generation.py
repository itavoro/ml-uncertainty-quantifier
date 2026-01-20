import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

def generate_sample_data():
    print("Generating sample dataset...")
    
    X, y = make_classification(
        n_samples=1000,
        n_features=128,
        n_classes=10,
        n_informative=90,
        n_redundant=25,
        random_state=42
    )
    
    feature_cols = [f"feature_{i}" for i in range(128)]
    df = pd.DataFrame(X, columns=feature_cols)
    df['target'] = y
    df['timestamp'] = pd.date_range(start='2024-01-01', periods=1000, freq='1h')
    
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_parquet("data/raw/data.parquet")
    print(f"✓ Generated {len(df)} samples")
    
    train_end = int(len(df) * 0.7)
    val_end = train_end + int(len(df) * 0.15)
    
    train_df = df[:train_end]
    val_df = df[train_end:val_end]
    test_df = df[val_end:]
    
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_df.to_parquet("data/processed/train.parquet")
    val_df.to_parquet("data/processed/val.parquet")
    test_df.to_parquet("data/processed/test.parquet")
    
    print(f"✓ Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"✓ Data saved to data/ directory")
    
    return df

if __name__ == "__main__":
    generate_sample_data()
    print("\nData generation complete!")
