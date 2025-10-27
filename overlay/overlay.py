import io
import logging
import os
import uvicorn

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import StreamingResponse
from PIL import Image, ImageFont, ImageDraw 

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mlflow_inference")

app = FastAPI(title="Material Classification Overlay Service",
              description="Service to overlay classification results on images.",
              version="1.0.0")


def draw_overlay(image: Image.Image,
                 predicted_class: str,
                 confidence: float) -> Image.Image:
    """Overlay the predicted class and confidence on the image."""
    pos = (6, 6)
    rgb = (255, 255, 255)
    img = image.convert("RGB")

    # Draw the prediction on the image
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    text = f"{predicted_class}: {confidence:.2f}"


    # Text size and optional background box for readability
    bbox = draw.textbbox(pos, text, font=font)
    logger.info("Adding text background")
    (x0, y0, x1, y1) = bbox
    padding = 4
    draw.rectangle(
        [(x0 - padding, y0 - padding), (x1 + padding, y1 + padding)],
        fill=(0, 0, 0),
    )

    logger.info("Adding text overlay")
    draw.text(pos, text, fill=rgb, font=font)
    return img

@app.get("/healthz")
def healthz():
    return {"status": "ok", "service": "mxr-material-overlay"}

@app.post("/overlay", response_class=StreamingResponse)
async def overlay(file: UploadFile = File(..., description="Image file"),
            predicted_class: str = Query(..., description="Predicted label, e.g. 'metal'"),
            confidence: float = Query(..., ge=0.0, le=1.0, description="Confidence in between 0 and 1"),
            ):
    """API endpoint to overlay classification results on an image."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")
    
    fmt = file.content_type.split("/")[-1].upper()

    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw))
        logger.info(f"image loaded successfully with size: {image.size}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load image file: {e}")
    
    try:
        out_img = draw_overlay(image, predicted_class=predicted_class, confidence=confidence)
    except Exception as e:
        logger.exception("Overlay failed")
        raise HTTPException(status_code=500, detail=f"Overlay error: {e}") from e

    buf = io.BytesIO()
    out_img.save(buf, format=fmt)
    buf.seek(0)
    logger.info("Overlay completed successfully")
    return StreamingResponse(buf, media_type=file.content_type)

app.get("/")
def root():
    return {"service": "mxr-material-overlay", "endpoints": ["/healthz", "/overlay (POST, multipart)"]}

if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description="Run Material Classification overlay API")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "7070")))
    args = parser.parse_args()

    uvicorn.run("overlay:app", host=args.host, port=args.port, log_level="info", reload=False)