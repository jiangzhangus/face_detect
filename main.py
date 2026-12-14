"""FastAPI backend for YuNet face detection."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("YUNET_MODEL_PATH", BASE_DIR / "face_detection_yunet_2023mar.onnx"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", 10 * 1024 * 1024))

app = FastAPI(
    title="YuNet Face Detection API",
    description="Detect faces in uploaded images with OpenCV YuNet.",
    version="1.0.0",
)
_detector = None
_detector_lock = Lock()


def get_detector():
    """Load the YuNet model once, creating a detector per input image size."""
    global _detector
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"YuNet model not found: {MODEL_PATH}")
    return cv2.FaceDetectorYN.create(
        str(MODEL_PATH), "", (320, 320),
        float(os.getenv("YUNET_SCORE_THRESHOLD", "0.9")),
        float(os.getenv("YUNET_NMS_THRESHOLD", "0.3")),
        int(os.getenv("YUNET_TOP_K", "5000")),
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    """Serve the browser UI for uploading images and viewing detections."""
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH.name, "model_loaded": _detector is not None}


@app.post("/detect")
async def detect(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WebP, etc.)"),
    score_threshold: float = Query(0.9, ge=0.0, le=1.0),
    nms_threshold: float = Query(0.3, ge=0.0, le=1.0),
    top_k: int = Query(5000, ge=1, le=10000),
):
    """Detect faces in an image and return boxes, landmarks, and confidence scores."""
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_IMAGE_BYTES} byte limit")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image; upload a valid image file")
    height, width = image.shape[:2]

    try:
        with _detector_lock:
            global _detector
            if _detector is None:
                _detector = get_detector()
            _detector.setInputSize((width, height))
            _detector.setScoreThreshold(score_threshold)
            _detector.setNMSThreshold(nms_threshold)
            _detector.setTopK(top_k)
            _, faces = _detector.detect(image)
    except (cv2.error, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"YuNet detector unavailable: {exc}") from exc

    detections = []
    if faces is not None:
        for face in faces:
            values = face.tolist()
            detections.append({
                "box": {"x": round(values[0], 2), "y": round(values[1], 2),
                        "width": round(values[2], 2), "height": round(values[3], 2)},
                "landmarks": {
                    "right_eye": {"x": round(values[4], 2), "y": round(values[5], 2)},
                    "left_eye": {"x": round(values[6], 2), "y": round(values[7], 2)},
                    "nose_tip": {"x": round(values[8], 2), "y": round(values[9], 2)},
                    "right_mouth_corner": {"x": round(values[10], 2), "y": round(values[11], 2)},
                    "left_mouth_corner": {"x": round(values[12], 2), "y": round(values[13], 2)},
                },
                "confidence": round(values[14], 6),
            })

    return {"image": {"width": width, "height": height}, "count": len(detections), "faces": detections}
