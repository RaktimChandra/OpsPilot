"""A live port for any OpenAI-compatible chat-completions endpoint.

The only file in the project that names a provider's wire format. Works with
OpenAI, Groq, Together, OpenRouter, a local Ollama or vLLM server — anything
that speaks `POST /chat/completions`. Configured from the environment:

    OPSPILOT_LLM_BASE_URL   e.g. https://api.openai.com/v1
    OPSPILOT_LLM_API_KEY
    OPSPILOT_LLM_MODEL      e.g. gpt-4o-mini

Requires the `llm` extra (`pip install opspilot[llm]`). Use it wrapped in a
recording `Cassette`, so a live run leaves behind a replayable test.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from opspilot.model.port import ModelRequest, ModelResponse

__all__ = ["OpenAICompatiblePort"]


@dataclass(frozen=True, slots=True)
class OpenAICompatiblePort:
    base_url: str
    api_key: str
    model: str
    timeout: float = 30.0

    @classmethod
    def from_env(cls) -> OpenAICompatiblePort:
        try:
            return cls(
                base_url=os.environ["OPSPILOT_LLM_BASE_URL"].rstrip("/"),
                api_key=os.environ["OPSPILOT_LLM_API_KEY"],
                model=os.environ["OPSPILOT_LLM_MODEL"],
            )
        except KeyError as missing:
            raise RuntimeError(f"set {missing.args[0]} to use a live model") from None

    def complete(self, request: ModelRequest) -> ModelResponse:  # pragma: no cover
        import httpx  # optional dependency, imported only when a live call happens

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
        }
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage", {})
        return ModelResponse(
            text=body["choices"][0]["message"]["content"],
            model=str(body.get("model", self.model)),
            call_id=request.key,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
        )
