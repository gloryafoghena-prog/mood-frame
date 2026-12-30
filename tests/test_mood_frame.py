"""Automated tests for MoodFrame."""

from __future__ import annotations

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from main import app
from vision.classifier import AFFECTNET_CLASSES, compute_softmax, prepare_affectnet_tensor


def test_softmax_distribution() -> None:
    probs = compute_softmax(np.array([0.8, -0.4, 1.5, 0.2, 0.0, -0.9, 0.3, 0.1]))
    assert np.isclose(np.sum(probs), 1.0)
    assert np.all(probs >= 0.0)


def test_affectnet_tensor_shape() -> None:
    dummy = np.full((100, 100, 3), 120, dtype=np.uint8)
    tensor = prepare_affectnet_tensor(dummy, balance_light=True)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32


def test_health_route() -> None:
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["classes"] == AFFECTNET_CLASSES


def test_upload_analysis() -> None:
    client = TestClient(app)
    img = Image.new("RGB", (140, 140), color=(115, 90, 75))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    res = client.post(
        "/analyze/upload",
        files={"photo": ("sample.jpg", buf.getvalue(), "image/jpeg")},
        data={"balance_light": "true"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["top_emotion"] in AFFECTNET_CLASSES
    assert body["preview_image"].startswith("data:image/jpeg;base64,")
