from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram
import time
from datetime import datetime
import yaml
from pathlib import Path
import uvicorn
import threading

from services.api.schemas import (
    PredictionRequest,
    BatchPredictionRequest,
    PredictionResponse,
    BatchPredictionResponse,
    HealthResponse
)
from services.api.model_service import ModelRegistry


app = FastAPI(
    title="ML Uncertainty System API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

prediction_counter = Counter(
    'predictions_total',
    'Total number of predictions',
    ['model_type', 'status']
)

prediction_latency = Histogram(
    'prediction_latency_seconds',
    'Prediction latency in seconds',
    ['model_type']
)

# Initialize registry but don't load models at import time
model_registry = ModelRegistry()
config = None

start_time = time.time()
total_requests = 0
requests_lock = threading.Lock()


@app.on_event("startup")
async def startup_event():
    global config
    
    # Load config with error handling
    config_path = Path("config/model_config.yaml")
    if not config_path.exists():
        print(f"Warning: Config file not found at {config_path}")
        return
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Load models with error handling for missing model files
        for model_type in ["mc_dropout", "ensemble", "conformal"]:
            try:
                model_registry.load_model(model_type, config['model'])
            except FileNotFoundError as e:
                print(f"Warning: Could not load {model_type} model: {e}")
            except Exception as e:
                print(f"Warning: Error loading {model_type} model: {e}")
        
        try:
            model_registry.load_meta_model(config['model'])
        except Exception as e:
            print(f"Warning: Could not load meta model: {e}")
        
    except Exception as e:
        print(f"Error loading configuration: {e}")
    
    # Setup Prometheus instrumentation
    Instrumentator().instrument(app).expose(app)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        models_loaded=model_registry.get_loaded_models(),
        uptime_seconds=time.time() - start_time,
        total_requests=total_requests
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    global total_requests
    with requests_lock:
        total_requests += 1
    
    start = time.time()
    
    try:
        with prediction_latency.labels(model_type=request.model_type).time():
            result = model_registry.predict(
                features=request.features,
                method=request.model_type,
                return_uncertainty=request.return_uncertainty
            )
        
        latency_ms = (time.time() - start) * 1000
        
        prediction_counter.labels(
            model_type=request.model_type,
            status="success"
        ).inc()
        
        response = PredictionResponse(
            prediction=result['prediction'],
            uncertainties={
                request.model_type: {
                    "prediction": result['prediction'],
                    "uncertainty": result.get('uncertainty', 0.0),
                    "confidence": 1.0 - result.get('uncertainty', 0.0),
                    "method": request.model_type,
                    "timestamp": datetime.now()
                }
            } if request.return_uncertainty else None,
            meta_reliability=result.get('meta_reliability'),
            meta_confidence=result.get('meta_confidence'),
            latency_ms=latency_ms,
            timestamp=datetime.now()
        )
        
        return response
    
    except Exception as e:
        prediction_counter.labels(
            model_type=request.model_type,
            status="error"
        ).inc()
        
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    global total_requests
    with requests_lock:
        total_requests += len(request.features_batch)
    
    start = time.time()
    
    try:
        results = model_registry.predict_batch(
            features_batch=request.features_batch,
            method=request.model_type,
            return_uncertainty=request.return_uncertainty
        )
        
        predictions = []
        for result in results:
            pred_start = time.time()
            
            response = PredictionResponse(
                prediction=result['prediction'],
                uncertainties={
                    request.model_type: {
                        "prediction": result['prediction'],
                        "uncertainty": result.get('uncertainty', 0.0),
                        "confidence": 1.0 - result.get('uncertainty', 0.0),
                        "method": request.model_type,
                        "timestamp": datetime.now()
                    }
                } if request.return_uncertainty else None,
                meta_reliability=result.get('meta_reliability'),
                meta_confidence=result.get('meta_confidence'),
                latency_ms=(time.time() - pred_start) * 1000,
                timestamp=datetime.now()
            )
            
            predictions.append(response)
            
            prediction_counter.labels(
                model_type=request.model_type,
                status="success"
            ).inc()
        
        total_latency = (time.time() - start) * 1000
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_latency_ms=total_latency,
            avg_latency_ms=total_latency / len(predictions)
        )
    
    except Exception as e:
        prediction_counter.labels(
            model_type=request.model_type,
            status="error"
        ).inc()
        
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/summary")
async def get_metrics_summary():
    return {
        "total_predictions": total_requests,
        "uptime_seconds": time.time() - start_time,
        "models_loaded": model_registry.get_loaded_models()
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=4
    )
