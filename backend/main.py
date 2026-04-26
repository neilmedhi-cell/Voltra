import os
import joblib
import logging
import numpy as np
from typing import Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from field_surge import MLSurrogate
from physics_engine import VoltraPhysics

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Global instances
physics = VoltraPhysics()
models = {
    "fuse": None,
    "wire": None,
    "fault": None
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load models
    models_dir = 'models'
    required_models = {
        "fuse": "fuse_model.pkl",
        "wire": "wire_model.pkl",
        "fault": "fault_model.pkl"
    }
    
    for key, filename in required_models.items():
        path = os.path.join(models_dir, filename)
        if os.path.exists(path):
            try:
                models[key] = joblib.load(path)
                logger.info(f"Loaded {key} model from {path}")
            except Exception as e:
                logger.error(f"Failed to load {key} model: {e}")
        else:
            logger.warning(f"Model file not found: {path}. Predictions will be empty.")
    
    yield
    # Shutdown: Clean up if needed
    pass

app = FastAPI(title="Voltra API", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize(v) for v in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    return obj

def process_request(scenario: str, params: Dict[str, Any]):
    """Helper to combine physics evaluation and ML prediction"""
    # 1. Physics Evaluation
    try:
        physics_result = physics.evaluate(scenario, params)
    except Exception as e:
        logger.error(f"Physics evaluation failed for {scenario}: {e}")
        raise HTTPException(status_code=400, detail=f"Physics error: {str(e)}")

    # 2. ML Prediction
    ml_data = {
        "ml_score": None,
        "ml_uncertainty": None,
        "confidence_low": None,
        "confidence_high": None
    }
    
    surrogate = models.get(scenario)
    if surrogate and surrogate.is_trained:
        try:
            score, uncertainty = surrogate.predict(params)
            ml_data = {
                "ml_score": round(score, 2),
                "ml_uncertainty": round(uncertainty, 2),
                "confidence_low": round(score - 2 * uncertainty, 2),
                "confidence_high": round(score + 2 * uncertainty, 2)
            }
        except Exception as e:
            logger.warning(f"ML prediction failed for {scenario}: {e}")

    # Combine results
    return {**physics_result, **ml_data}

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/size/fuse")
async def size_fuse(params: Dict[str, Any]):
    """
    Input params: load_watts, voltage, power_factor, safety_factor, n_circuits
    """
    return sanitize(process_request("fuse", params))

@app.post("/size/wire")
async def size_wire(params: Dict[str, Any]):
    """
    Input params: load_watts, voltage, power_factor, cable_length_m, installation, ambient_temp_c, circuit_type
    """
    return sanitize(process_request("wire", params))

@app.post("/diagnose/fault")
async def diagnose_fault(params: Dict[str, Any]):
    """
    Input params: supply_ok, load_voltage_v, continuity, resistance_ohms, breaker_tripped, visible_damage
    """
    return sanitize(process_request("fault", params))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
