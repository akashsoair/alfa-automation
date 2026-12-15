"""HTTP client for the Qwen3-VL /generate API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests


class VlmClient:
    def __init__(self, vlm_cfg: dict[str, Any]):
        self.base_url = vlm_cfg["base_url"].rstrip("/")
        self.generate_path = vlm_cfg.get("generate_path", "/generate")
        self.timeout_s = float(vlm_cfg.get("timeout_s", 120))
        self.api_key_header = vlm_cfg.get("api_key_header", "X-API-Key")
        self.api_key_env = vlm_cfg.get("api_key_env", "ALFA_VLM_API_KEY")
        self.defaults = {
            "max_new_tokens": vlm_cfg.get("max_new_tokens", 256),
            "temperature": vlm_cfg.get("temperature", 0.0),
            "top_p": vlm_cfg.get("top_p", 1.0),
            "top_k": vlm_cfg.get("top_k", 0),
            "repetition_penalty": vlm_cfg.get("repetition_penalty", 1.0),
            "max_side": vlm_cfg.get("max_side", 1024),
        }

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        api_key = os.environ.get(self.api_key_env, "")
        if api_key:
            headers[self.api_key_header] = api_key
        return headers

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
            "max_new_tokens": overrides.get(
                "max_new_tokens", self.defaults["max_new_tokens"]
            ),
            "temperature": overrides.get("temperature", self.defaults["temperature"]),
            "top_p": overrides.get("top_p", self.defaults["top_p"]),
            "top_k": overrides.get("top_k", self.defaults["top_k"]),
            "repetition_penalty": overrides.get(
                "repetition_penalty", self.defaults["repetition_penalty"]
            ),
            "max_side": overrides.get("max_side", self.defaults["max_side"]),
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
            resp.raise_for_status()
            return resp.json()
        finally:
            for fh in opened:
                fh.close()

    def generate_text(
        self,
        prompt: str,
        image_paths: list[str | Path] | None = None,
        system_prompt: str | None = None,
        **overrides: Any,
    ) -> str:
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
