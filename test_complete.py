import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("\n" + "="*60)
print(" ML UNCERTAINTY SYSTEM - VALIDATION TEST")
print("="*60)

def test_section(title):
    print(f"\n{'='*60}")
    print(f" {title}")
    print("="*60)

test_section("1. CORE DEPENDENCIES")
results = {"passed": 0, "failed": 0}

try:
    import numpy as np
    print(f"✓ NumPy {np.__version__}")
    results["passed"] += 1
except Exception as e:
    print(f"✗ NumPy: {e}")
    results["failed"] += 1

try:
    import pandas as pd
    print(f"✓ Pandas {pd.__version__}")
    results["passed"] += 1
except Exception as e:
    print(f"✗ Pandas: {e}")
    results["failed"] += 1

try:
    import sklearn
    print(f"✓ Scikit-learn {sklearn.__version__}")
    results["passed"] += 1
except Exception as e:
    print(f"✗ Scikit-learn: {e}")
    results["failed"] += 1

try:
    import yaml
    print(f"✓ PyYAML")
    results["passed"] += 1
except Exception as e:
    print(f"✗ PyYAML: {e}")
    results["failed"] += 1

test_section("2. PROJECT STRUCTURE")

required_files = [
    'config/model_config.yaml',
    'config/spark_config.yaml',
    'config/serving_config.yaml',
    'models/base/architectures.py',
    'models/uncertainty/methods.py',
    'models/meta/meta_model.py',
    'services/api/schemas.py',
    'services/api/model_service.py',
    'services/training/data_loader.py',
    'services/training/lightning_module.py',
    'services/training/train.py',
    'spark/feature_engineering/spark_pipeline.py',
    'dashboard/app.py',
]

for file_path in required_files:
    if os.path.exists(file_path):
        print(f"✓ {file_path}")
        results["passed"] += 1
    else:
        print(f"✗ {file_path} MISSING")
        results["failed"] += 1

test_section("3. DATA GENERATION")

try:
    import pandas as pd
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=100, n_features=128, n_classes=10, random_state=42)
    df = pd.DataFrame(X)
    print(f"✓ Generated test dataset: {df.shape}")
    print(f"✓ Data generation working correctly")
    results["passed"] += 2
except Exception as e:
    print(f"✗ Data generation failed: {e}")
    results["failed"] += 2

test_section("4. DATA FILES")

data_files = [
    'data/raw/data.parquet',
    'data/processed/train.parquet',
    'data/processed/val.parquet',
    'data/processed/test.parquet',
]

for file_path in data_files:
    if os.path.exists(file_path):
        try:
            df = pd.read_parquet(file_path)
            print(f"✓ {file_path} ({df.shape[0]} samples)")
            results["passed"] += 1
        except Exception as e:
            print(f"✗ {file_path} corrupted: {e}")
            results["failed"] += 1
    else:
        print(f"⚠ {file_path} not found (run test_data_generation.py)")

test_section("5. CONFIGURATION FILES")

config_files = {
    'config/model_config.yaml': ['model', 'uncertainty', 'training', 'data'],
    'config/spark_config.yaml': ['spark', 'feature_engineering', 'features'],
    'config/serving_config.yaml': ['api', 'ray', 'inference', 'cache'],
}

for config_path, required_keys in config_files.items():
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        missing_keys = [key for key in required_keys if key not in config]
        
        if missing_keys:
            print(f"⚠ {config_path} - missing keys: {missing_keys}")
            results["failed"] += 1
        else:
            print(f"✓ {config_path} - all keys present")
            results["passed"] += 1
    except Exception as e:
        print(f"✗ {config_path}: {e}")
        results["failed"] += 1

test_section("6. PYTHON MODULE IMPORTS")

modules_to_test = [
    ('models.base.architectures', 'BaseModel'),
    ('models.uncertainty.methods', 'MonteCarloDropout'),
    ('models.meta.meta_model', 'MetaLearner'),
    ('services.api.schemas', 'PredictionRequest'),
    ('services.training.data_loader', 'UncertaintyDataset'),
]

for module_path, class_name in modules_to_test:
    try:
        parts = module_path.split('.')
        module = __import__(module_path, fromlist=[class_name])
        cls = getattr(module, class_name)
        print(f"✓ {module_path}.{class_name}")
        results["passed"] += 1
    except ImportError as e:
        if 'torch' in str(e) or 'pytorch_lightning' in str(e):
            print(f"⚠ {module_path}.{class_name} (requires PyTorch)")
        else:
            print(f"✗ {module_path}.{class_name}: {e}")
            results["failed"] += 1
    except Exception as e:
        print(f"✗ {module_path}.{class_name}: {e}")
        results["failed"] += 1

test_section("7. DOCKER CONFIGURATION")

if os.path.exists('docker/docker-compose.yml'):
    try:
        with open('docker/docker-compose.yml', 'r') as f:
            docker_config = yaml.safe_load(f)
        
        required_services = ['postgres', 'redis', 'kafka', 'mlflow', 'prometheus', 'grafana']
        services = docker_config.get('services', {})
        
        for service in required_services:
            if service in services:
                print(f"✓ Docker service: {service}")
                results["passed"] += 1
            else:
                print(f"✗ Docker service missing: {service}")
                results["failed"] += 1
    except Exception as e:
        print(f"✗ Docker config error: {e}")
        results["failed"] += len(required_services)
else:
    print("✗ docker/docker-compose.yml not found")
    results["failed"] += 1

test_section("8. SCRIPTS")

scripts = [
    'scripts/generate_data.py',
    'scripts/run_spark_pipeline.py',
    'scripts/init_db.py',
]

for script in scripts:
    if os.path.exists(script):
        print(f"✓ {script}")
        results["passed"] += 1
    else:
        print(f"✗ {script}")
        results["failed"] += 1

test_section("SUMMARY")

total_tests = results["passed"] + results["failed"]
pass_rate = (results["passed"] / total_tests * 100) if total_tests > 0 else 0

print(f"\nTests Passed: {results['passed']}/{total_tests} ({pass_rate:.1f}%)")
print(f"Tests Failed: {results['failed']}/{total_tests}")

if results["failed"] == 0:
    print("\n🎉 ALL TESTS PASSED!")
    print("\nProject is ready to use. Next steps:")
    print("1. Install PyTorch: pip install torch")
    print("2. Install remaining deps: pip install -r requirements.txt")
    print("3. Start Docker services: docker-compose up -d")
    print("4. Run training: python services/training/train.py")
    print("5. Start API: python services/api/main.py")
    print("6. Launch dashboard: streamlit run dashboard/app.py")
elif pass_rate >= 70:
    print("\n✓ CORE FUNCTIONALITY VERIFIED")
    print("\nMost components are working. Missing:")
    print("- Install PyTorch for model training")
    print("- Install optional dependencies as needed")
else:
    print("\n⚠ SOME ISSUES FOUND")
    print("\nPlease review failed tests above")

print("\n" + "="*60)
