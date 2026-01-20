import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Testing ML Uncertainty System...")
print("=" * 50)

print("\n1. Testing basic imports...")
try:
    import numpy as np
    import pandas as pd
    import yaml
    print("   ✓ numpy, pandas, yaml")
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n2. Testing sklearn...")
try:
    from sklearn.datasets import make_classification
    print("   ✓ sklearn")
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n3. Testing data generation...")
try:
    from scripts.generate_data import generate_classification_data
    print("   ✓ Data generation module")
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n4. Testing Spark imports...")
try:
    import pyspark
    print("   ✓ PySpark available")
except:
    print("   ⚠ PySpark not installed (optional for testing)")

print("\n5. Testing FastAPI imports...")
try:
    import fastapi
    import pydantic
    print("   ✓ FastAPI and Pydantic")
except:
    print("   ⚠ FastAPI not installed")

print("\n6. Testing PyTorch imports...")
try:
    import torch
    print(f"   ✓ PyTorch {torch.__version__}")
except:
    print("   ⚠ PyTorch not installed")

print("\n7. Testing project structure...")
required_dirs = [
    'models/base',
    'models/uncertainty',
    'models/meta',
    'services/api',
    'services/training',
    'spark/feature_engineering',
    'config'
]

for dir_path in required_dirs:
    if os.path.exists(dir_path):
        print(f"   ✓ {dir_path}")
    else:
        print(f"   ✗ {dir_path} missing")

print("\n8. Testing config files...")
config_files = [
    'config/model_config.yaml',
    'config/spark_config.yaml',
    'config/serving_config.yaml'
]

for config_file in config_files:
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r') as f:
                yaml.safe_load(f)
            print(f"   ✓ {config_file}")
        except Exception as e:
            print(f"   ✗ {config_file} - {e}")
    else:
        print(f"   ✗ {config_file} missing")

print("\n" + "=" * 50)
print("Testing complete!")
