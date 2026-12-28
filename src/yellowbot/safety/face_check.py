"""Face detection for image-to-image requests using OpenCV YuNet.

YuNet (MIT license, bundled in safety/assets/) is trained on real human faces
(WIDER FACE). In adult mode, any img2img upload where YuNet detects a human
face is automatically downgraded to SFW mode for that request.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

log = logging.getLogger("yellowbot.safety.face")

DEFAULT_MODEL_PATH = Path(__file__).parent / "assets" / "face_detection_yunet_2023mar.onnx"


class FaceChecker:
    """Thread-safe wrapper around cv2.FaceDetectorYN."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        score_threshold: float = 0.7,
        max_side: int = 1024,
    ) -> None:
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH)
        self.score_threshold = float(score_threshold)
        self.max_side = int(max_side)
        self._lock = threading.Lock()

    def has_face(self, image_bytes: bytes) -> bool:
        """Return True if a human face is detected (or conservatively on decode error)."""
        if not image_bytes:
            return False
        try:
            import cv2
            import numpy as np
        except ImportError:
            log.warning("opencv-python-headless not installed; conservatively treating upload as containing a face.")
            return True

        if not self.model_path.exists():
            log.warning("YuNet model missing at %s; conservatively treating upload as containing a face.", self.model_path)
            return True

        try:
            arr = np.frombuffer(image_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                log.warning("Could not decode uploaded image for face check; conservatively returning True.")
                return True

            h, w = img.shape[:2]
            scale = min(1.0, self.max_side / float(max(h, w)))
            if scale < 1.0:
                img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
                h, w = img.shape[:2]

            with self._lock:
                detector = cv2.FaceDetectorYN.create(
                    str(self.model_path),
                    "",
                    (w, h),
                    score_threshold=self.score_threshold,
                    nms_threshold=0.3,
                    top_k=500,
                )
                _, faces = detector.detect(img)
            return faces is not None and len(faces) > 0
        except Exception:
            log.exception("Face detection error; conservatively returning True.")
            return True
