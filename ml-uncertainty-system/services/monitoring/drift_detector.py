from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
import pandas as pd
from datetime import datetime
import json


class DriftMonitor:
    def __init__(self, reference_data: pd.DataFrame):
        self.reference_data = reference_data
        self.column_mapping = ColumnMapping()
    
    def check_drift(self, current_data: pd.DataFrame) -> dict:
        report = Report(metrics=[
            DataDriftPreset(),
            DataQualityPreset()
        ])
        
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        result = report.as_dict()
        
        return {
            'timestamp': datetime.now().isoformat(),
            'dataset_drift': result['metrics'][0]['result']['dataset_drift'],
            'n_drifted_features': result['metrics'][0]['result']['number_of_drifted_columns'],
            'drift_score': result['metrics'][0]['result']['share_of_drifted_columns']
        }
    
    def save_report(self, current_data: pd.DataFrame, output_path: str):
        report = Report(metrics=[
            DataDriftPreset(),
            DataQualityPreset()
        ])
        
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        report.save_html(output_path)


def monitor_predictions(
    reference_path: str,
    current_path: str,
    output_path: str = "reports/drift_report.html"
):
    reference_data = pd.read_parquet(reference_path)
    current_data = pd.read_parquet(current_path)
    
    monitor = DriftMonitor(reference_data)
    
    drift_results = monitor.check_drift(current_data)
    
    print("Drift Monitoring Results:")
    print(json.dumps(drift_results, indent=2))
    
    monitor.save_report(current_data, output_path)
    print(f"Report saved to {output_path}")
    
    return drift_results
