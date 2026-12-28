"""Unit test for the bundled OpenCV YuNet face checker."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

from yellowbot.safety.face_check import DEFAULT_MODEL_PATH, FaceChecker


def _solid_png() -> bytes:
    img = Image.new("RGB", (256, 256), color=(120, 150, 200))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 180, 180), fill=(220, 180, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_yunet_model_bundled_and_runs():
    assert DEFAULT_MODEL_PATH.exists(), f"Missing bundled model: {DEFAULT_MODEL_PATH}"
    checker = FaceChecker()
    # Blank/geometric image should not be detected as a human face.
    assert checker.has_face(_solid_png()) is False


def test_face_checker_fails_closed_on_corrupt_bytes():
    checker = FaceChecker()
    assert checker.has_face(b"not-an-image") is True


def test_face_checker_fails_closed_on_missing_model():
    checker = FaceChecker(model_path=Path("/nonexistent/model.onnx"))
    assert checker.has_face(_solid_png()) is True
