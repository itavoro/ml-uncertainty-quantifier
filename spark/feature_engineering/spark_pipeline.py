from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType
import yaml
from pathlib import Path


class SparkFeatureEngineer:
    def __init__(self, config_path: str = "config/spark_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.spark = self._init_spark()
    
    def _init_spark(self) -> SparkSession:
        spark_config = self.config['spark']
        
        return (SparkSession.builder
                .appName(spark_config['app_name'])
                .master(spark_config['master'])
                .config("spark.executor.memory", spark_config['executor_memory'])
                .config("spark.driver.memory", spark_config['driver_memory'])
                .config("spark.sql.adaptive.enabled", "true")
                .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
                .getOrCreate())
    
    def load_data(self, path: str, format: str = "parquet") -> DataFrame:
        return self.spark.read.format(format).load(path)
    
    def create_numerical_features(self, df: DataFrame, cols: list) -> DataFrame:
        feature_types = self.config['feature_engineering']['features']['numerical']
        
        for col in cols:
            if 'mean' in feature_types:
                df = df.withColumn(f"{col}_mean", F.mean(col).over(Window.partitionBy()))
            
            if 'std' in feature_types:
                df = df.withColumn(f"{col}_std", F.stddev(col).over(Window.partitionBy()))
            
            if 'min' in feature_types:
                df = df.withColumn(f"{col}_min", F.min(col).over(Window.partitionBy()))
            
            if 'max' in feature_types:
                df = df.withColumn(f"{col}_max", F.max(col).over(Window.partitionBy()))
            
            if 'median' in feature_types:
                df = df.withColumn(f"{col}_median", 
                                 F.expr(f"percentile_approx({col}, 0.5)").over(Window.partitionBy()))
            
            if 'q25' in feature_types:
                df = df.withColumn(f"{col}_q25",
                                 F.expr(f"percentile_approx({col}, 0.25)").over(Window.partitionBy()))
            
            if 'q75' in feature_types:
                df = df.withColumn(f"{col}_q75",
                                 F.expr(f"percentile_approx({col}, 0.75)").over(Window.partitionBy()))
        
        return df
    
    def create_categorical_features(self, df: DataFrame, cols: list) -> DataFrame:
        feature_types = self.config['feature_engineering']['features']['categorical']
        
        for col in cols:
            if 'frequency' in feature_types:
                freq_df = df.groupBy(col).count().withColumnRenamed("count", f"{col}_freq")
                df = df.join(freq_df, on=col, how="left")
            
            if 'one_hot' in feature_types:
                from pyspark.ml.feature import StringIndexer, OneHotEncoder
                
                indexer = StringIndexer(inputCol=col, outputCol=f"{col}_index")
                df = indexer.fit(df).transform(df)
                
                encoder = OneHotEncoder(inputCol=f"{col}_index", outputCol=f"{col}_vec")
                df = encoder.fit(df).transform(df)
        
        return df
    
    def create_temporal_features(self, df: DataFrame, timestamp_col: str) -> DataFrame:
        feature_types = self.config['feature_engineering']['features']['temporal']
        
        if 'hour' in feature_types:
            df = df.withColumn('hour', F.hour(timestamp_col))
        
        if 'day_of_week' in feature_types:
            df = df.withColumn('day_of_week', F.dayofweek(timestamp_col))
        
        if 'month' in feature_types:
            df = df.withColumn('month', F.month(timestamp_col))
        
        df = df.withColumn('is_weekend', 
                          F.when(F.col('day_of_week').isin([1, 7]), 1).otherwise(0))
        
        return df
    
    def create_interaction_features(self, df: DataFrame, col_pairs: list) -> DataFrame:
        for col1, col2 in col_pairs:
            df = df.withColumn(f"{col1}_{col2}_interaction", 
                             F.col(col1) * F.col(col2))
            
            df = df.withColumn(f"{col1}_{col2}_ratio",
                             F.when(F.col(col2) != 0, F.col(col1) / F.col(col2))
                              .otherwise(0))
        
        return df
    
    def create_rolling_features(
        self,
        df: DataFrame,
        col: str,
        window_sizes: list = [3, 7, 14]
    ) -> DataFrame:
        for window_size in window_sizes:
            window_spec = (Window.orderBy('timestamp')
                          .rowsBetween(-window_size, 0))
            
            df = df.withColumn(
                f"{col}_rolling_mean_{window_size}",
                F.mean(col).over(window_spec)
            )
            
            df = df.withColumn(
                f"{col}_rolling_std_{window_size}",
                F.stddev(col).over(window_spec)
            )
        
        return df
    
    def save_features(self, df: DataFrame, output_path: str, format: str = "parquet"):
        n_partitions = self.config['feature_engineering']['n_partitions']
        
        (df.repartition(n_partitions)
           .write
           .mode("overwrite")
           .format(format)
           .save(output_path))
    
    def stop(self):
        self.spark.stop()


def run_feature_pipeline(
    input_path: str,
    output_path: str,
    numerical_cols: list,
    categorical_cols: list,
    timestamp_col: str = None
):
    engineer = SparkFeatureEngineer()
    
    df = engineer.load_data(input_path)
    
    df = engineer.create_numerical_features(df, numerical_cols)
    df = engineer.create_categorical_features(df, categorical_cols)
    
    if timestamp_col:
        df = engineer.create_temporal_features(df, timestamp_col)
        df = engineer.create_rolling_features(df, numerical_cols[0])
    
    interaction_pairs = [(numerical_cols[i], numerical_cols[i+1]) 
                         for i in range(len(numerical_cols)-1)]
    df = engineer.create_interaction_features(df, interaction_pairs)
    
    engineer.save_features(df, output_path)
    engineer.stop()
