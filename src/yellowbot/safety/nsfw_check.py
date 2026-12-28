"""Lazy-loaded NSFW image classifier used to enforce SFW mode outputs."""

from __future__ import annotations

import io
import logging
import threading

log = logging.getLogger("yellowbot.safety.nsfw")


class NSFWChecker:
    """Wraps a Hugging Face image-classification pipeline (default: Falconsai/nsfw_image_detection)."""

    def __init__(
        self,
        model_name: str = "Falconsai/nsfw_image_detection",
        *,
        threshold: float = 0.5,
    ) -> None:
        self.model_name = model_name
        self.threshold = float(threshold)
        self._pipe = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._pipe is not None:
                return self._pipe
            from transformers import pipeline

            log.info("Loading SFW output classifier: %s", self.model_name)
            self._pipe = pipeline("image-classification", model=self.model_name, device=-1)
            return self._pipe

    def score_nsfw(self, image_bytes: bytes) -> float:
        """Return probability in [0, 1] that the image is NSFW."""
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        pipe = self._load()
        results = pipe(img)
        for item in results:
            if str(item.get("label", "")).lower() == "nsfw":
                return float(item.get("score", 0.0))
        raise ValueError(f"Classifier {self.model_name!r} returned no 'nsfw' label: {results!r}")

    def is_nsfw(self, image_bytes: bytes) -> bool:
        """Return True if the image exceeds the NSFW threshold (fails closed on error)."""
        try:
            return self.score_nsfw(image_bytes) >= self.threshold
        except Exception:
            log.exception("NSFW classifier failed; failing closed in SFW mode.")
            return True
