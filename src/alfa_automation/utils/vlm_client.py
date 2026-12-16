"""HTTP client for Qwen3-VL (/generate) and OpenAI-compatible chat APIs."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

import requests


# Live VLM host limits (GET /health).
MAX_NEW_TOKENS = 2048
MAX_IMAGE_SIDE = 1080


def _clamp_int(value: Any, *, default: int, lo: int, hi: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = default
    return max(lo, min(hi, n))


class VlmClient:
    def __init__(self, vlm_cfg: dict[str, Any]):
        base_url = str(vlm_cfg.get("base_url") or "").strip().rstrip("/")
        if not base_url:
            raise ValueError("vlm.base_url is required")
        self.base_url = base_url
        # "generate" = multipart /generate; "openai_chat" = /v1/chat/completions
        self.api_style = str(vlm_cfg.get("api_style", "generate")).strip().lower()
        self.generate_path = vlm_cfg.get("generate_path", "/generate")
        self.chat_path = vlm_cfg.get("chat_path", "/v1/chat/completions")
        self.model = vlm_cfg.get("model", "")
        self.timeout_s = float(vlm_cfg.get("timeout_s", 120))
        self.api_key_header = vlm_cfg.get("api_key_header", "X-API-Key")
        self.api_key_env = vlm_cfg.get("api_key_env", "ALFA_VLM_API_KEY")
        self.defaults = {
            "max_new_tokens": _clamp_int(
                vlm_cfg.get("max_new_tokens", MAX_NEW_TOKENS),
                default=MAX_NEW_TOKENS,
                lo=1,
                hi=MAX_NEW_TOKENS,
            ),
            "temperature": vlm_cfg.get("temperature", 0.0),
            "top_p": vlm_cfg.get("top_p", 1.0),
            "top_k": vlm_cfg.get("top_k", 0),
            "repetition_penalty": vlm_cfg.get("repetition_penalty", 1.0),
            "max_side": _clamp_int(
                vlm_cfg.get("max_side", 1024),
                default=1024,
                lo=1,
                hi=MAX_IMAGE_SIDE,
            ),
        }

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if json_body:
            headers["Content-Type"] = "application/json"
        api_key = os.environ.get(self.api_key_env, "")
        if api_key:
            # OpenAI-style Bearer when using chat completions without a custom header name.
            if self.api_style == "openai_chat" and self.api_key_header == "X-API-Key":
                headers["Authorization"] = f"Bearer {api_key}"
            else:
                headers[self.api_key_header] = api_key
        return headers

    @staticmethod
    def _image_data_url(path: Path, max_side: int = 1024) -> str:
        """Encode image as data URL; downscale so longest side <= max_side."""
        import cv2
        import numpy as np

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Failed to read image for VLM: {path}")
        height, width = image.shape[:2]
        long_side = max(width, height)
        if max_side and long_side > max_side:
            scale = max_side / float(long_side)
            image = cv2.resize(
                image,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError(f"Failed to JPEG-encode image: {path}")
        b64 = base64.b64encode(np.asarray(buf).tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        system_prompt: str | None = None,
        **overrides: Any,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{self.generate_path}"
        data: dict[str, Any] = {
            "prompt": prompt,
            "max_new_tokens": _clamp_int(
                overrides.get("max_new_tokens", self.defaults["max_new_tokens"]),
                default=int(self.defaults["max_new_tokens"]),
                lo=1,
                hi=MAX_NEW_TOKENS,
            ),
            "temperature": overrides.get("temperature", self.defaults["temperature"]),
            "top_p": overrides.get("top_p", self.defaults["top_p"]),
            "top_k": overrides.get("top_k", self.defaults["top_k"]),
            "repetition_penalty": overrides.get(
                "repetition_penalty", self.defaults["repetition_penalty"]
            ),
            "max_side": _clamp_int(
                overrides.get("max_side", self.defaults["max_side"]),
                default=int(self.defaults["max_side"]),
                lo=1,
                hi=MAX_IMAGE_SIDE,
            ),
        }
        if system_prompt:
            data["system_prompt"] = system_prompt

        files = []
        opened = []
        try:
            for path in image_paths or []:
                p = Path(path)
                fh = p.open("rb")
                opened.append(fh)
                files.append(("images", (p.name, fh, "application/octet-stream")))

            resp = requests.post(
                url,
                data=data,
                files=files or None,
                headers=self._headers(),
                timeout=self.timeout_s,
            )
            if not resp.ok:
                raise requests.HTTPError(
                    f"{resp.status_code} for {url}: {resp.text[:500]}",
                    response=resp,
                )
            return resp.json()
        finally:
            for fh in opened:
                fh.close()

    def chat_completions(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        system_prompt: str | None = None,
        **overrides: Any,
    ) -> dict[str, Any]:
        """OpenAI-compatible POST /v1/chat/completions with optional vision images."""
        url = f"{self.base_url}{self.chat_path}"
        max_side = int(overrides.get("max_side", self.defaults["max_side"]))
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for path in image_paths or []:
            p = Path(path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self._image_data_url(p, max_side=max_side)},
                }
            )

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        body: dict[str, Any] = {
            "model": overrides.get("model", self.model),
            "messages": messages,
            "temperature": overrides.get("temperature", self.defaults["temperature"]),
            "top_p": overrides.get("top_p", self.defaults["top_p"]),
            "max_tokens": overrides.get(
                "max_new_tokens", self.defaults["max_new_tokens"]
            ),
        }

        resp = requests.post(
            url,
            json=body,
            headers=self._headers(json_body=True),
            timeout=self.timeout_s,
        )
        if not resp.ok:
            raise requests.HTTPError(
                f"{resp.status_code} for {url}: {resp.text[:500]}",
                response=resp,
            )
        return resp.json()

    def generate_text(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        system_prompt: str | None = None,
        **overrides: Any,
    ) -> str:
        if self.api_style in {"openai_chat", "chat", "openai"}:
            payload = self.chat_completions(
                prompt,
                image_paths=image_paths,
                system_prompt=system_prompt,
                **overrides,
            )
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                message = choices[0].get("message") or {}
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content
                if isinstance(content, list):
                    parts = [
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    ]
                    joined = "".join(parts).strip()
                    if joined:
                        return joined
            raise ValueError(f"Unexpected chat completion response: {list(payload)}")

        payload = self.generate(
            prompt,
            image_paths=image_paths,
            system_prompt=system_prompt,
            **overrides,
        )
        for key in ("text", "answer", "output", "generated_text", "response"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value
        # Common nested shapes
        if isinstance(payload.get("data"), dict):
            for key in ("text", "answer", "output"):
                value = payload["data"].get(key)
                if isinstance(value, str) and value.strip():
                    return value
        raise ValueError(f"Unexpected VLM response keys: {list(payload)}")
