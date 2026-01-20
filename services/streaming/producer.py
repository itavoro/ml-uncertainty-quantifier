from kafka import KafkaProducer
import json
import time
import numpy as np
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()


class DataProducer:
    def __init__(
        self,
        bootstrap_servers: str = None,
        topic: str = None
    ):
        self.bootstrap_servers = bootstrap_servers or os.getenv(
            'KAFKA_BOOTSTRAP_SERVERS',
            'localhost:9092'
        )
        self.topic = topic or os.getenv('KAFKA_TOPIC', 'model_predictions')
        
        self.producer = KafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
    
    def generate_sample_data(self, n_features: int = 128):
        return {
            'features': np.random.randn(n_features).tolist(),
            'timestamp': datetime.now().isoformat(),
            'request_id': f"req_{int(time.time() * 1000)}"
        }
    
    def produce_stream(
        self,
        n_samples: int = 1000,
        delay: float = 0.1,
        n_features: int = 128
    ):
        for i in range(n_samples):
            data = self.generate_sample_data(n_features)
            
            self.producer.send(self.topic, value=data)
            
            if (i + 1) % 100 == 0:
                print(f"Produced {i + 1} samples")
            
            time.sleep(delay)
        
        self.producer.flush()
        print(f"Completed producing {n_samples} samples")
    
    def close(self):
        self.producer.close()


if __name__ == "__main__":
    producer = DataProducer()
    
    try:
        print("Starting data production...")
        producer.produce_stream(n_samples=10000, delay=0.05)
    except KeyboardInterrupt:
        print("\nStopping producer...")
    finally:
        producer.close()
