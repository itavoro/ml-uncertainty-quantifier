import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

def test_parquet_files():
    print("Testing Parquet files...")
    print("=" * 50)
    
    files_to_check = [
        'data/raw/data.parquet',
        'data/processed/train.parquet',
        'data/processed/val.parquet',
        'data/processed/test.parquet'
    ]
    
    for filepath in files_to_check:
        try:
            df = pd.read_parquet(filepath)
            print(f"\n✓ {filepath}")
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns[:5])}... (showing first 5)")
            print(f"  Sample:")
            print(df.head(2))
        except Exception as e:
            print(f"\n✗ {filepath}: {e}")
    
    print("\n" + "=" * 50)
    print("File check complete!")

if __name__ == "__main__":
    test_parquet_files()
