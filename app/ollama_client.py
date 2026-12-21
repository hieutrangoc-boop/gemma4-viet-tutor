"""Async client for Ollama's native HTTP API (/api/tags and /api/chat)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Optional

import httpx


class OllamaConnectionError(RuntimeError):
    """Raised when Ollama cannot be reached or returns an unrecoverable error."""


def _model_sort_key(model: dict[str, Any], default_model: str) -> tuple[int, int, str]:
    name = str(model.get("name") or "")
    lower = name.lower()
    is_default = 0 if lower == default_model.lower() else 1
    is_gemma4 = 0 if lower.startswith("gemma4") else 1
    return (is_default, is_gemma4, lower)


class OllamaClient:
    """Thin async wrapper around Ollama's native REST API."""

    def __init__(
        self,
        base_url: str,
        default_model: str = "gemma4:e4b",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self._transport = transport
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            transport=self._transport,
            timeout=httpx.Timeout(connect=3.0, read=120.0, write=10.0, pool=5.0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def list_models(self) -> dict[str, Any]:
        """Inspect installed Ollama models and check whether the default model is pulled."""
        try:
            resp = await self._client.get("/api/tags", timeout=3.0)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            return {
                "connected": False,
                "base_url": self.base_url,
                "models": [],
                "default_model": self.default_model,
                "has_default_model": False,
                "error": f"Could not connect to Ollama at {self.base_url}: {exc}",
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "connected": False,
                "base_url": self.base_url,
                "models": [],
                "default_model": self.default_model,
                "has_default_model": False,
                "error": f"Ollama returned an invalid response: {exc}",
            }

        raw_models = payload.get("models") if isinstance(payload, dict) else []
        models: list[dict[str, Any]] = []
        if isinstance(raw_models, list):
            for item in raw_models:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or item.get("model") or "").strip()
                if not name:
                    continue
                models.append(
                    {
                        "name": name,
                        "size": item.get("size", 0),
                        "modified_at": item.get("modified_at", ""),
                        "family": (item.get("details") or {}).get("family", ""),
                        "parameter_size": (item.get("details") or {}).get("parameter_size", ""),
                    }
                )

        models.sort(key=lambda m: _model_sort_key(m, self.default_model))
        names_lower = {m["name"].lower() for m in models}
        default_lower = self.default_model.lower()
        has_default = default_lower in names_lower or any(
            name.startswith(f"{default_lower}-") for name in names_lower
        )

        return {
            "connected": True,
            "base_url": self.base_url,
            "models": models,
            "default_model": self.default_model,
            "has_default_model": has_default,
            "error": None,
        }

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        think: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream chat events from Ollama native `/api/chat`.

        Never combines `format` with `think: false` (Ollama bug #15260). If an older
        Ollama build or non-thinking model rejects the `think` field with HTTP 400,
        retries once without `think`.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {
                "temperature": 0.4,
                "num_ctx": 8192,
            },
        }

        try:
            async for event in self._stream_once(payload, retry_without_think=True):
                yield event
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaConnectionError(
                f"Ollama is not reachable at {self.base_url}. Run `ollama serve` to start it."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise OllamaConnectionError(
                f"Ollama timed out while generating with model `{model}`."
            ) from exc

    async def _stream_once(
        self,
        payload: dict[str, Any],
        retry_without_think: bool,
    ) -> AsyncIterator[dict[str, Any]]:
        async with self._client.stream("POST", "/api/chat", json=payload) as resp:
            if resp.status_code == 400 and retry_without_think and "think" in payload:
                body = (await resp.aread()).decode("utf-8", errors="ignore")
                if "think" in body.lower():
                    fallback_payload = {k: v for k, v in payload.items() if k != "think"}
                    async for event in self._stream_once(
                        fallback_payload, retry_without_think=False
                    ):
                        yield event
                    return
                raise OllamaConnectionError(f"Ollama rejected the request (400): {body.strip()}")

            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="ignore")
                try:
                    err_msg = json.loads(body).get("error") or body.strip()
                except ValueError:
                    err_msg = body.strip()
                raise OllamaConnectionError(
                    f"Ollama error ({resp.status_code}): {err_msg or 'Unknown error'}"
                )

            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError:
                    continue

                if chunk.get("error"):
                    raise OllamaConnectionError(f"Ollama error: {chunk['error']}")

                message = chunk.get("message") or {}
                thinking = message.get("thinking")
                if thinking:
                    yield {"type": "thinking", "text": str(thinking)}

                content = message.get("content")
                if content:
                    yield {"type": "content", "text": str(content)}

                if chunk.get("done"):
                    yield {
                        "type": "done",
                        "eval_count": chunk.get("eval_count"),
                        "total_duration": chunk.get("total_duration"),
                        "model": chunk.get("model") or payload["model"],
                    }
                    return
