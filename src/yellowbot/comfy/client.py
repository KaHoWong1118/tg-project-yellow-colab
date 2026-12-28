"""Async ComfyUI REST client with retries and friendly error classification."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

import httpx

log = logging.getLogger("yellowbot.comfy")


class ComfyError(RuntimeError):
    """Base error with a user-safe message."""


class ComfyUnreachableError(ComfyError):
    pass


class ComfyOOMError(ComfyError):
    pass


class ComfyTimeoutError(ComfyError):
    pass


class ComfyWorkflowError(ComfyError):
    pass


def _classify_error_text(text: str) -> ComfyError:
    low = text.lower()
    if "out of memory" in low or "cuda error" in low or "allocat" in low and "memory" in low:
        return ComfyOOMError(
            "GPU ran out of memory. Try a smaller aspect ratio, lower --n (batch size), or restart the Colab runtime."
        )
    if "value_not_in_list" in low or "ckpt_name" in low or "lora_name" in low:
        return ComfyWorkflowError(
            "Model or LoRA was not found by ComfyUI. Check /model or /lora and try again."
        )
    if "mat1 and mat2" in low or "size mismatch" in low or "shape" in low:
        return ComfyWorkflowError(
            "Model/LoRA mismatch (e.g. an SD 1.5 LoRA used with an SDXL checkpoint)."
        )
    return ComfyError(f"ComfyUI failed: {text[:240]}")


class ComfyClient:
    """Thin async wrapper around the ComfyUI HTTP API."""

    def __init__(self, base_url: str, *, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        """Return /system_stats JSON or raise ComfyUnreachableError."""
        client = await self._http()
        try:
            r = await client.get(f"{self.base_url}/system_stats", timeout=10.0)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            raise ComfyUnreachableError(f"ComfyUI is unreachable at {self.base_url}") from exc

    async def _list_loader_options(self, node_name: str, input_key: str) -> list[str]:
        client = await self._http()
        try:
            r = await client.get(f"{self.base_url}/object_info/{node_name}", timeout=15.0)
            r.raise_for_status()
            data = r.json()
            opts = data[node_name]["input"]["required"][input_key][0]
            if isinstance(opts, list):
                return [str(x) for x in opts]
            return []
        except httpx.HTTPError as exc:
            raise ComfyUnreachableError(f"Could not query ComfyUI for {node_name}.") from exc
        except (KeyError, IndexError, TypeError):
            return []

    async def list_checkpoints(self) -> list[str]:
        return await self._list_loader_options("CheckpointLoaderSimple", "ckpt_name")

    async def list_loras(self) -> list[str]:
        return await self._list_loader_options("LoraLoader", "lora_name")

    async def list_upscale_models(self) -> list[str]:
        return await self._list_loader_options("UpscaleModelLoader", "model_name")

    async def upload_image(self, image_bytes: bytes, filename: str | None = None) -> str:
        """Upload an image to ComfyUI's input directory and return its stored name."""
        name = filename or f"tg_{uuid.uuid4().hex[:10]}.png"
        client = await self._http()
        try:
            r = await client.post(
                f"{self.base_url}/upload/image",
                files={"image": (name, image_bytes, "image/png")},
                data={"overwrite": "true"},
            )
            r.raise_for_status()
            body = r.json()
            return str(body.get("name") or name)
        except httpx.ConnectError as exc:
            raise ComfyUnreachableError("ComfyUI is not responding.") from exc
        except httpx.HTTPError as exc:
            raise ComfyError(f"Failed to upload image to ComfyUI: {exc}") from exc

    async def run_workflow(
        self,
        workflow: dict[str, Any],
        *,
        job_timeout: float = 900.0,
        poll_interval: float = 1.0,
        output_node_id: str = "9",
    ) -> list[bytes]:
        """Submit a workflow, poll until complete, and return output image bytes."""
        client = await self._http()
        payload = {"prompt": workflow, "client_id": uuid.uuid4().hex}
        try:
            r = await client.post(f"{self.base_url}/prompt", json=payload)
        except httpx.HTTPError as exc:
            raise ComfyUnreachableError("ComfyUI is not responding.") from exc

        if r.status_code != 200:
            raise _classify_error_text(r.text)

        try:
            prompt_id = r.json().get("prompt_id")
        except ValueError as exc:
            raise ComfyError("ComfyUI returned invalid JSON for /prompt.") from exc
        if not prompt_id:
            raise ComfyError("ComfyUI did not return a prompt_id.")

        deadline = time.monotonic() + job_timeout
        consecutive_errors = 0
        while time.monotonic() < deadline:
            await asyncio.sleep(poll_interval)
            try:
                h = await client.get(f"{self.base_url}/history/{prompt_id}")
                h.raise_for_status()
                hist = h.json()
                consecutive_errors = 0
            except (httpx.HTTPError, ValueError) as exc:
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    raise ComfyUnreachableError("Lost connection to ComfyUI while generating.") from exc
                continue

            entry = hist.get(prompt_id) if isinstance(hist, dict) else None
            if not entry:
                continue

            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                msgs = status.get("messages") or []
                detail = ""
                for msg in msgs:
                    if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
                        info = msg[1] if isinstance(msg[1], dict) else {}
                        detail = str(info.get("exception_message") or info)
                        break
                raise _classify_error_text(detail or str(status))

            images_meta = (entry.get("outputs") or {}).get(output_node_id, {}).get("images") or []
            if images_meta:
                results: list[bytes] = []
                for img in images_meta:
                    try:
                        v = await client.get(
                            f"{self.base_url}/view",
                            params={
                                "filename": img["filename"],
                                "subfolder": img.get("subfolder", ""),
                                "type": img.get("type", "output"),
                            },
                        )
                        v.raise_for_status()
                    except httpx.HTTPError as exc:
                        raise ComfyUnreachableError("Failed to download generated image from ComfyUI.") from exc
                    results.append(v.content)
                return results
            if status.get("completed"):
                return []

        raise ComfyTimeoutError(
            f"Generation timed out after {int(job_timeout)}s. Try fewer steps or a smaller size."
        )
