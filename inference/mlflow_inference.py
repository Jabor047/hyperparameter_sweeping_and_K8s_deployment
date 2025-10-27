import io
import logging
import mlflow
import os
import time
import torch
import torchvision.transforms as transforms
import uvicorn

from contextlib import asynccontextmanager
from data_models import PredictionResult
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from httpx import AsyncClient
from typing import Union
from utils import post_with_retries

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mlflow_inference")

CLIENT_TIMEOUT = float(os.getenv("CLIENT_TIMEOUT", "10.0"))

MODEL_URI = os.getenv("MODEL_URI", "/app/models")
OVERLAY_URL = os.getenv("OVERLAY_URL", "http://localhost:7070")
THRESHOLD = float(os.getenv("THRESHOLD", "0.8"))

CLASS_NAMES = [
    "fabric", "foliage", "glass", "leather", "metal", 
    "paper", "plastic", "stone", "water", "wood"]

# To run model from specific mlflow experiment and run

# from hyperparameter_sweep import get_or_create_experiment
# experiment_id = get_or_create_experiment("Material_Classification_Optimization")
# df = mlflow.search_runs(experiment_ids=[experiment_id], 
#                 filter_string="attributes.run_name='Hyperparameter_Sweep' AND metric.best_value=92.66666666666667")
# run_id = df.iloc[0].run_id
# logger.info(f"Loading model from run ID: {run_id}")
# model_uri = "runs:/{}/scripted_model".format(run_id)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global device, model
    device = select_device()
    logger.info(f"Using device: {device}")
    global client
    client = AsyncClient(timeout=CLIENT_TIMEOUT)
    logger.info(f"HTTP client initialized with timeout {CLIENT_TIMEOUT}s")
    try:
        model = load_model(MODEL_URI)
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise e
    yield
    # Cleanup if needed
    await client.aclose()
    logger.info("Shutting down inference service.")

app = FastAPI(title="Material Classification Inference API",
              description="API for classifying material images using a pre-trained MLflow model.",
              version="1.0.0",
              lifespan=lifespan)

def select_device() -> torch.device:
    try:
        if torch.cuda.is_available():
            return torch.device("cuda")
        # MPS check can throw on non-mac platforms, guard it
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except Exception:
        pass
    return torch.device("cpu")

def load_model(uri: str):
    logger.info(f"Loading model from MLflow URI: {uri}")
    m = mlflow.pytorch.load_model(model_uri=uri, map_location=device)
    return m

def classify_pil(image: Image.Image) -> dict:
    """Run model inference on a PIL image and return class + confidence."""
    assert model is not None and device is not None
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    input_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
    
    predicted_class = CLASS_NAMES[predicted_idx.item()]
    confidence = confidence.item()
    logger.info(f"Predicted class: {predicted_class} with confidence {confidence:.4f}")

    return {
        "class": predicted_class,
        "confidence": float(confidence)
    }


@app.get("/healthz", response_class=JSONResponse)
async def health_check():
    ok = model is not None and device is not None
    details = {}

    try:
        r2 = await client.get(f"{OVERLAY_URL}/healthz")
        details["overlay"] = r2.json()
        ok = ok and (r2.status_code == 200)
    except Exception as e:
        details["overlay_error"] = str(e)
        ok = False
    return JSONResponse(status_code=200 if ok else 503,
                        content={"status": "ok" if ok else "unavailable",
                                 "device": str(device) if device else None,
                                 "model_loaded": MODEL_URI if model else None,
                                 **details})

@app.post("/predict", response_model=PredictionResult)
async def predict_image(
    id: str = Query(None, description="Optional ID for the request"),
    file: UploadFile = File(...)):
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")
    
    logger.info(f"Receiving request from id: {id}")
    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load image file: {e}")

    t0 = time.perf_counter()
    try:
        result = classify_pil(image)
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {e}") from e

    return PredictionResult(
        id=id,
        class_name=result["class"],
        confidence=result["confidence"],
        latency_ms=(time.perf_counter() - t0) * 1000,
        device=str(device)
    )

@app.post("/predict_and_overlay", response_class=Union[PredictionResult, StreamingResponse])
async def predict_and_overlay(
    file: UploadFile = File(..., description="Image file")):
    """API endpoint to overlay classification results on an image."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw))
        logger.info(f"image loaded successfully with size: {image.size}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load image file: {e}")
    
    t0 = time.perf_counter()
    try:
        result = classify_pil(image)
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {e}") from e
    
    decision = "overlay" if result["confidence"] >= THRESHOLD else "pass" 

    if decision == "pass":
        logger.info(f"image prediction below threshold {THRESHOLD}, not overlaying text")
        return PredictionResult(
            class_name=result["class"],
            confidence=result["confidence"],
            latency_ms=(time.perf_counter() - t0) * 1000,
            device=str(device)
        )
    
    logger.info(f"image prediction above threshold {THRESHOLD}, calling overlay service")
    params = {
        "predicted_class": result["class"],
        "confidence": result["confidence"]
    }
    image_file = (file.filename, raw, file.content_type)
    response = await post_with_retries(client, f"{OVERLAY_URL}/overlay", files={"file": image_file}, params=params)
    if response.status_code != 200:
        raise HTTPException(status_code=response.status_code, detail=f"Overlay service error: {response.text}")
    
    return StreamingResponse(
        io.BytesIO(response.content),
        media_type=file.content_type,
        headers={
            "X-Predicted-Class": result["class"],
            "X-Confidence": str(result["confidence"]),
            "X-Latency-Ms": str((time.perf_counter() - t0) * 1000),
            "X-Device": str(device)
        }
    )

@app.get("/")
def root():
    return JSONResponse({"service": "mxr-material-classifier", "endpoints": ["/healthz", "/predict (POST)"]})


if __name__ == "__main__":
    
    import argparse
    parser = argparse.ArgumentParser(description="Run Material Classification Inference API")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8080")))
    args = parser.parse_args()

    uvicorn.run("mlflow_inference:app", host=args.host, port=args.port, log_level="info", reload=False)