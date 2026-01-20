from spark.feature_engineering.spark_pipeline import run_feature_pipeline
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/raw/data.parquet")
    parser.add_argument("--output", type=str, default="data/processed/features.parquet")
    
    args = parser.parse_args()
    
    numerical_cols = [f"feature_{i}" for i in range(10)]
    categorical_cols = []
    
    print(f"Running Spark feature engineering pipeline...")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    
    run_feature_pipeline(
        input_path=args.input,
        output_path=args.output,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        timestamp_col='timestamp'
    )
    
    print("Feature engineering complete")


if __name__ == "__main__":
    main()
