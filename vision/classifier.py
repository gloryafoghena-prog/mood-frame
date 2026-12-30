"""Vision classifier for MoodFrame using YuNet + AffectNet EfficientNet-B0."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import requests

AFFECTNET_CLASSES = [
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
]

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
AFFECTNET_URL = (
    "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/"
    "models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx"
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def compute_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _download_if_missing(dest: Path, url: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    resp = requests.get(url, timeout=90)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def balance_lighting_lab(bgr_crop: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE on the CIE LAB luminance channel to handle shadows and varied skin tones."""
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def prepare_affectnet_tensor(bgr_crop: np.ndarray, balance_light: bool = True) -> np.ndarray:
    """Resize face crop to 224x224 RGB NCHW normalized tensor for EfficientNet-B0."""
    img = balance_lighting_lab(bgr_crop) if balance_light else bgr_crop
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)


def align_face_by_eyes(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    right_eye: tuple[float, float],
    left_eye: tuple[float, float],
) -> np.ndarray:
    """Rotate face upright around the eye midpoint and return a padded square crop."""
    h, w = frame_bgr.shape[:2]
    x, y, bw, bh = box
    dx = left_eye[0] - right_eye[0]
    dy = left_eye[1] - right_eye[1]
    angle = math.degrees(math.atan2(dy, dx))

    cx = x + bw / 2.0
    cy = y + bh / 2.0
    if abs(angle) > 2.0:
        rot_mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.warpAffine(
            frame_bgr, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    else:
        rotated = frame_bgr

    pad_x = int(bw * 0.14)
    pad_y = int(bh * 0.16)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)
    crop = rotated[y1:y2, x1:x2]
    return crop if crop.size > 0 else frame_bgr


class MoodClassifier:
    """Lazy-loading ONNX emotion recognizer backed by YuNet and AffectNet B0."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or (Path(__file__).resolve().parent.parent / "models")
        self._session: ort.InferenceSession | None = None
        self._input_name: str = ""
        self._yunet_path: Path | None = None

    def _ensure_loaded(self) -> None:
        if self._session is None:
            model_path = _download_if_missing(
                self.models_dir / "enet_b0_8_best_afew.onnx", AFFECTNET_URL
            )
            self._session = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
        if self._yunet_path is None:
            self._yunet_path = _download_if_missing(
                self.models_dir / "face_detection_yunet_2023mar.onnx", YUNET_URL
            )

    def _locate_primary_face(self, bgr: np.ndarray) -> dict[str, Any] | None:
        h, w = bgr.shape[:2]
        detector = cv2.FaceDetectorYN.create(
            str(self._yunet_path), "", (w, h), score_threshold=0.55, nms_threshold=0.3
        )
        _, faces = detector.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        best = max(faces, key=lambda f: float(f[2] * f[3]))
        x, y, bw, bh = int(best[0]), int(best[1]), int(best[2]), int(best[3])
        return {
            "box": (max(0, x), max(0, y), max(1, bw), max(1, bh)),
            "right_eye": (float(best[4]), float(best[5])),
            "left_eye": (float(best[6]), float(best[7])),
            "landmarks": [
                {"x": float(best[4]) / w, "y": float(best[5]) / h},
                {"x": float(best[6]) / w, "y": float(best[7]) / h},
                {"x": float(best[8]) / w, "y": float(best[9]) / h},
                {"x": float(best[10]) / w, "y": float(best[11]) / h},
                {"x": float(best[12]) / w, "y": float(best[13]) / h},
            ],
        }

    def predict(
        self,
        bgr: np.ndarray,
        balance_light: bool = True,
        include_preview: bool = False,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        h, w = bgr.shape[:2]
        face = self._locate_primary_face(bgr)

        if face is not None:
            crop = align_face_by_eyes(bgr, face["box"], face["right_eye"], face["left_eye"])
            face_found = True
            bx, by, bw, bh = face["box"]
            norm_box = {"x": bx / w, "y": by / h, "w": bw / w, "h": bh / h}
            landmarks = face["landmarks"]
        else:
            crop = bgr
            face_found = False
            norm_box = None
            landmarks = []

        t_orig = prepare_affectnet_tensor(crop, balance_light=balance_light)
        t_flip = prepare_affectnet_tensor(cv2.flip(crop, 1), balance_light=balance_light)

        logits_a = self._session.run(None, {self._input_name: t_orig})[0][0]
        logits_b = self._session.run(None, {self._input_name: t_flip})[0][0]
        probs = compute_softmax((logits_a + logits_b) / 2.0)

        scores = {
            label: round(float(probs[i]) * 100.0, 2)
            for i, label in enumerate(AFFECTNET_CLASSES)
        }
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_conf = ranked[0]

        result: dict[str, Any] = {
            "face_detected": face_found,
            "top_emotion": top_label,
            "confidence": top_conf,
            "scores": scores,
            "box": norm_box,
            "landmarks": landmarks,
        }

        if include_preview:
            canvas = bgr.copy()
            if face is not None:
                bx, by, bw, bh = face["box"]
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (246, 149, 0), 2)
                cv2.putText(
                    canvas,
                    f"{top_label} ({top_conf:.1f}%)",
                    (bx, max(24, by - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (246, 149, 0),
                    2,
                )
            ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                result["preview_image"] = (
                    "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
                )

        return result
