from pydantic import BaseModel

class PredictionResult(BaseModel):
    id: str | None = None
    class_name: str
    confidence: float
    latency_ms: float
    device: str