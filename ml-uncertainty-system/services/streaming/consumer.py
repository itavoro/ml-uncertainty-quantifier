from kafka import KafkaConsumer
import json
import requests
from datetime import datetime
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import pandas as pd

load_dotenv()


class PredictionConsumer:
    def __init__(
        self,
        bootstrap_servers: str = None,
        topic: str = None,
        api_url: str = None,
        db_uri: str = None
    ):
        self.bootstrap_servers = bootstrap_servers or os.getenv(
            'KAFKA_BOOTSTRAP_SERVERS',
            'localhost:9092'
        )
        self.topic = topic or os.getenv('KAFKA_TOPIC', 'model_predictions')
        self.api_url = api_url or "http://localhost:8000/predict"
        
        self.consumer = KafkaConsumer(
            self.topic,
            bootstrap_servers=self.bootstrap_servers,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            group_id='prediction_consumer_group',
            auto_offset_reset='earliest'
        )
        
        db_host = os.getenv('POSTGRES_HOST', 'localhost')
        db_port = os.getenv('POSTGRES_PORT', '5432')
        db_name = os.getenv('POSTGRES_DB', 'ml_system')
        db_user = os.getenv('POSTGRES_USER', 'mluser')
        db_pass = os.getenv('POSTGRES_PASSWORD', 'mlpassword')
        
        self.db_uri = db_uri or f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
        self.engine = create_engine(self.db_uri)
        
        self.predictions_buffer = []
        self.buffer_size = 100
    
    def process_message(self, message):
        try:
            data = message.value
            
            response = requests.post(
                self.api_url,
                json={
                    "features": data['features'],
                    "return_uncertainty": True,
                    "model_type": "ensemble"
                },
                timeout=5
            )
            
            if response.status_code == 200:
                prediction_result = response.json()
                
                record = {
                    'request_id': data['request_id'],
                    'timestamp': data['timestamp'],
                    'prediction': str(prediction_result['prediction']),
                    'uncertainty': prediction_result['uncertainties']['ensemble']['uncertainty'] if prediction_result['uncertainties'] else 0.0,
                    'meta_reliability': prediction_result.get('meta_reliability'),
                    'meta_confidence': prediction_result.get('meta_confidence'),
                    'latency_ms': prediction_result['latency_ms'],
                    'processed_at': datetime.now()
                }
                
                self.predictions_buffer.append(record)
                
                if len(self.predictions_buffer) >= self.buffer_size:
                    self.flush_to_database()
                
                return True
            else:
                print(f"API error: {response.status_code}")
                return False
        
        except Exception as e:
            print(f"Error processing message: {e}")
            return False
    
    def flush_to_database(self):
        if self.predictions_buffer:
            df = pd.DataFrame(self.predictions_buffer)
            df.to_sql('predictions', self.engine, if_exists='append', index=False)
            
            print(f"Flushed {len(self.predictions_buffer)} predictions to database")
            self.predictions_buffer = []
    
    def consume_stream(self):
        print(f"Starting to consume from topic: {self.topic}")
        
        try:
            for message in self.consumer:
                success = self.process_message(message)
                
                if success and message.offset % 100 == 0:
                    print(f"Processed {message.offset} messages")
        
        except KeyboardInterrupt:
            print("\nStopping consumer...")
        finally:
            self.flush_to_database()
            self.consumer.close()


if __name__ == "__main__":
    consumer = PredictionConsumer()
    consumer.consume_stream()
