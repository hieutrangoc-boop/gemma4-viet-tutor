"""Tests for OllamaClient with mocked HTTP transport."""

import asyncio
import json

import httpx
import pytest

from app.ollama_client import OllamaClient, OllamaConnectionError


def test_list_models_sorts_gemma4_first():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "llama3.2:3b", "size": 2_000_000_000},
                    {"name": "gemma4:12b", "size": 8_000_000_000},
                    {"name": "gemma4:e4b", "size": 6_600_000_000},
                ]
            },
        )

    async def run():
        client = OllamaClient(
            "http://localhost:11434",
            default_model="gemma4:e4b",
            transport=httpx.MockTransport(handler),
        )
        try:
            info = await client.list_models()
        finally:
            await client.aclose()
        assert info["connected"] is True
        assert info["has_default_model"] is True
        assert [m["name"] for m in info["models"]] == [
            "gemma4:e4b",
            "gemma4:12b",
            "llama3.2:3b",
        ]

    asyncio.run(run())


def test_stream_chat_sends_think_false_and_parses_events():
    seen_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        lines = [
            json.dumps({"message": {"thinking": "checking tone"}, "done": False}),
            json.dumps({"message": {"content": "Hello "}, "done": False}),
            json.dumps({"message": {"content": "[[vi:ngại quá]]."}, "done": False}),
            json.dumps({"done": True, "eval_count": 12, "model": "gemma4:e4b"}),
        ]
        return httpx.Response(200, content="\n".join(lines).encode("utf-8"))

    async def run():
        client = OllamaClient(
            "http://localhost:11434",
            transport=httpx.MockTransport(handler),
        )
        events = []
        try:
            async for ev in client.stream_chat(
                model="gemma4:e4b",
                messages=[{"role": "user", "content": "ngại quá"}],
                think=False,
            ):
                events.append(ev)
        finally:
            await client.aclose()

        assert seen_bodies[0]["think"] is False
        assert "format" not in seen_bodies[0]
        assert events[0] == {"type": "thinking", "text": "checking tone"}
        assert events[1] == {"type": "content", "text": "Hello "}
        assert events[2] == {"type": "content", "text": "[[vi:ngại quá]]."}
        assert events[3]["type"] == "done"

    asyncio.run(run())


def test_stream_chat_retries_without_think_on_400():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        attempts.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "think is not supported by this model"})
        lines = [
            json.dumps({"message": {"content": "Recovered!"}, "done": False}),
            json.dumps({"done": True, "model": "legacy-model"}),
        ]
        return httpx.Response(200, content="\n".join(lines).encode("utf-8"))

    async def run():
        client = OllamaClient(
            "http://localhost:11434",
            transport=httpx.MockTransport(handler),
        )
        events = []
        try:
            async for ev in client.stream_chat(
                model="legacy-model",
                messages=[{"role": "user", "content": "hi"}],
                think=False,
            ):
                events.append(ev)
        finally:
            await client.aclose()

        assert len(attempts) == 2
        assert "think" in attempts[0]
        assert "think" not in attempts[1]
        assert events[0] == {"type": "content", "text": "Recovered!"}

    asyncio.run(run())


def test_stream_chat_connect_error_raises_clear_exception():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    async def run():
        client = OllamaClient(
            "http://localhost:11434",
            transport=httpx.MockTransport(handler),
        )
        try:
            with pytest.raises(OllamaConnectionError, match="ollama serve"):
                async for _ in client.stream_chat("gemma4:e4b", [{"role": "user", "content": "hi"}]):
                    pass
        finally:
            await client.aclose()

    asyncio.run(run())
