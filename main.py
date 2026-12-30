"""MoodFrame FastAPI application for live webcam and photo emotion analysis."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from vision.classifier import AFFECTNET_CLASSES, MoodClassifier

BASE_DIR = Path(__file__).resolve().parent
VIEW_HTML = BASE_DIR / "views" / "index.html"

app = FastAPI(title="MoodFrame", version="1.0.0")
classifier = MoodClassifier()


class LiveFramePayload(BaseModel):
    frame: str
    balance_light: bool = True


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not read image bytes.")
    return img


@app.get("/", response_class=HTMLResponse)
def serve_home() -> HTMLResponse:
    return HTMLResponse(VIEW_HTML.read_text(encoding="utf-8"))


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "app": "MoodFrame",
        "model": "AffectNet EfficientNet-B0 (ONNX)",
        "classes": AFFECTNET_CLASSES,
    }


@app.post("/analyze/upload")
async def analyze_upload(
    photo: UploadFile = File(...),
    balance_light: bool = Form(True),
) -> dict:
    raw = await photo.read()
    img = _decode_image_bytes(raw)
    return classifier.predict(img, balance_light=balance_light, include_preview=True)


@app.post("/analyze/live")
def analyze_live(payload: LiveFramePayload) -> dict:
    encoded = payload.frame.split(",", 1)[-1]
    try:
        raw = base64.b64decode(encoded)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 frame.") from exc
    img = _decode_image_bytes(raw)
    return classifier.predict(img, balance_light=payload.balance_light, include_preview=False)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8101)
