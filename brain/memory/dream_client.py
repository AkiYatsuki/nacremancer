"""Dream model transports and the shared dream-model builder.

This file owns HTTP/env/credential details only. The dream loop and action
protocol live in :mod:`brain.memory.dreaming`; callers build one model
instance per dream run and reuse it for every action.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from config.models import DREAM_BACKEND, DREAM_LLM, LLM

from .dreaming import ChatDreamModel, DreamModel

SILICONFLOW_DEFAULT_MODEL = DREAM_LLM


class ChatResponse:
    """Minimal response shape shared by the dream model transports."""

    def __init__(self, content: str, usage: dict | None = None) -> None:
        self.message = type("Message", (), {"content": content})()
        self.usage = usage or {}


class OpenAICompatChat:
    """Direct OpenAI-compatible chat call (e.g. SiliconFlow)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str | None = None,
        timeout: float = 120.0,
        urlopen_fn=None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._urlopen = urlopen_fn or urllib.request.urlopen

    def __call__(self, *, model=None, messages, options=None):
        options = options or {}
        payload: dict[str, Any] = {
            "model": self.model or model,
            "messages": messages,
            "temperature": options.get("temperature", 0.2),
        }
        # Ollama uses num_ctx; OpenAI-compatible APIs do not understand it.
        if options.get("num_predict") is not None:
            payload["max_tokens"] = int(options["num_predict"])
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"OpenAI-compatible API failed ({exc.code}): {body}"
            ) from exc
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(
                "OpenAI-compatible API returned no choices: "
                f"{json.dumps(data, ensure_ascii=False)[:500]}"
            )
        content = (choices[0].get("message") or {}).get("content")
        return ChatResponse(content or "", usage=data.get("usage") or {})


def _load_env_value(name: str) -> str:
    path = Path(".env")
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            if key.strip() == name:
                return value.strip().strip('"').strip("'")
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"missing credential in environment or .env: {name}")
    return value


def build_dream_model(
    backend: str = DREAM_BACKEND,
    model_name: str | None = None,
    *,
    num_ctx: int = 8192,
) -> DreamModel:
    """Build the DreamModel for ``backend`` (``ollama`` or ``siliconflow``)."""
    if backend == "siliconflow":
        name = model_name or SILICONFLOW_DEFAULT_MODEL
        chat = OpenAICompatChat(
            base_url=os.environ.get(
                "SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"
            ),
            api_key=_load_env_value("SILICONFLOW_API_KEY"),
            model=name,
        )
        return ChatDreamModel(
            chat_fn=chat,
            model=name,
            options={"temperature": 0.2, "num_predict": 800},
        )
    return ChatDreamModel(model=model_name or LLM, options={"num_ctx": num_ctx})
