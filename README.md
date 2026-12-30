# mood-frame

Facial emotion recognition web app built with FastAPI and ONNX Runtime. Supports live browser webcam analysis and photo uploads.

## How it works

Faces are detected with OpenCV's YuNet model (`face_detection_yunet_2023mar.onnx`), aligned upright using eye landmarks, and balanced with CLAHE on the luminance channel in LAB color space. Each 224x224 RGB crop is scored by AffectNet EfficientNet-B0 (`enet_b0_8_best_afew.onnx`) across 8 classes: `anger`, `contempt`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, and `surprise`.

Both ONNX models download automatically into `models/` on first run. An offline grayscale/CLAHE dataset augmentation utility is included in `tools/augment_grayscale.py`.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

Open `http://127.0.0.1:8101` in a browser.

## Tests

```bash
python -m pytest -v
```

---

Afoghena Glory (`24AG034832`) · Financial Technology · CSC 331
