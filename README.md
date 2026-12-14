# YuNet Face Detection API

A minimal Python REST API that detects faces in uploaded images using OpenCV's YuNet model. The YuNet ONNX model is included in this project.

## Requirements

- Python 3.10+
- Dependencies in `requirements.txt`

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open <http://127.0.0.1:8000/docs> for interactive API documentation.

## Use the web interface

Run the server as above, then open <http://127.0.0.1:8000/>. Choose an image or drop one into the upload area, then select **Detect faces**. The preview draws a red rectangle around every detected face. The interface sends images to the same-origin API, so it does not require separate frontend hosting or CORS configuration.

## Endpoints

- `GET /` — browser interface for image upload and face-box preview
- `GET /health` — basic health check
- `POST /detect` — multipart form upload with field `file`; optional query parameters: `score_threshold` (0–1, default 0.9), `nms_threshold` (0–1, default 0.3), `top_k` (default 5000)

Example:

```bash
curl -X POST "http://127.0.0.1:8000/detect" -F "file=@portrait.jpg"
```

The response contains image dimensions, a face count, face bounding boxes, five facial landmarks, and confidence scores. Uploads are limited to 10 MiB by default. Set `MAX_IMAGE_BYTES` to change the limit, or `YUNET_MODEL_PATH` to use another YuNet ONNX model.
