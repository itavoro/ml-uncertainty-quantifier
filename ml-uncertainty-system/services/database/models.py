from sqlalchemy import Column, Integer, String, Float, DateTime, Text, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

Base = declarative_base()


class Prediction(Base):
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(255), unique=True, nullable=False)
    timestamp = Column(DateTime, nullable=False)
    prediction = Column(Text, nullable=False)
    uncertainty = Column(Float)
    meta_reliability = Column(Float)
    meta_confidence = Column(Float)
    latency_ms = Column(Float)
    processed_at = Column(DateTime, default=datetime.now)


class Experiment(Base):
    __tablename__ = 'experiments'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_name = Column(String(255), nullable=False)
    model_type = Column(String(100), nullable=False)
    parameters = Column(Text)
    train_loss = Column(Float)
    val_loss = Column(Float)
    test_loss = Column(Float)
    created_at = Column(DateTime, default=datetime.now)


class ModelVersion(Base):
    __tablename__ = 'model_versions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(255), nullable=False)
    version = Column(String(50), nullable=False)
    model_path = Column(String(500))
    metrics = Column(Text)
    created_at = Column(DateTime, default=datetime.now)
    is_active = Column(Integer, default=0)


class DriftMetrics(Base):
    __tablename__ = 'drift_metrics'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.now)
    feature_drift_score = Column(Float)
    prediction_drift_score = Column(Float)
    data_quality_score = Column(Float)
    alert_triggered = Column(Integer, default=0)


def get_engine():
    db_host = os.getenv('POSTGRES_HOST', 'localhost')
    db_port = os.getenv('POSTGRES_PORT', '5432')
    db_name = os.getenv('POSTGRES_DB', 'ml_system')
    db_user = os.getenv('POSTGRES_USER', 'mluser')
    db_pass = os.getenv('POSTGRES_PASSWORD', 'mlpassword')
    
    return create_engine(f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}")


def init_database():
    engine = get_engine()
    Base.metadata.create_all(engine)
    print("Database tables created successfully")


def get_session():
    engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()


if __name__ == "__main__":
    init_database()
