"""FastAPI endpoint tests for health, models, SSE chat, bilingual TTS, and vocab CRUD."""

import json
from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.tts import TTSService, TTSUnavailableError, speed_to_edge_rate
from app.vocab_store import VocabStore


class FakeOllamaClient:
    def __init__(self, connected: bool = True):
        self.connected = connected

    async def aclose(self):
        return None

    async def list_models(self):
        if not self.connected:
            return {
                "connected": False,
                "base_url": "http://localhost:11434",
                "models": [],
                "default_model": "gemma4:e4b",
                "has_default_model": False,
                "error": "offline",
            }
        return {
            "connected": True,
            "base_url": "http://localhost:11434",
            "models": [{"name": "gemma4:e4b", "size": 6_600_000_000, "parameter_size": "E4B"}],
            "default_model": "gemma4:e4b",
            "has_default_model": True,
            "error": None,
        }

    async def stream_chat(self, model, messages, think=False):
        if think:
            yield {"type": "thinking", "text": "Analyzing tone."}
        yield {"type": "content", "text": "The word [[vi:trân trọng]] means to cherish deeply. "}
        yield {"type": "content", "text": "You hear it in polite letters.\n\n---CA"}
        yield {"type": "content", "text": 'RD---\n{"word": "trân trọng", "meaning": "to cherish deeply", "register": "Formal", "examples": [{"vi": "Trân trọng cảm ơn.", "en": "Sincerely thank you."}]}'}
        yield {"type": "done", "model": model, "eval_count": 42}


class FakeTTSOnline(TTSService):
    async def _fetch_edge_audio(self, text: str, voice: str, rate: str) -> bytes:
        return f"MP3:{voice}:{rate}:{text}".encode("utf-8")


class FakeTTSOffline(TTSService):
    async def _fetch_edge_audio(self, text: str, voice: str, rate: str) -> bytes:
        raise TTSUnavailableError("No internet connection")


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events = []
    for frame in raw.strip().split("\n\n"):
        if not frame.strip():
            continue
        event_name = "message"
        data = {}
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        events.append((event_name, data))
    return events


def _make_client(tmp_path: Path, tts: Optional[TTSService] = None, connected: bool = True) -> TestClient:
    settings = Settings(
        ollama_base_url="http://localhost:11434",
        default_model="gemma4:e4b",
        en_voice="en-US-AvaMultilingualNeural",
        vi_voice="vi-VN-HoaiMyNeural",
        host="127.0.0.1",
        port=8000,
        data_dir=tmp_path,
    )
    app = create_app(
        settings=settings,
        ollama_client=FakeOllamaClient(connected=connected),
        tts_service=tts or FakeTTSOnline(),
        vocab_store=VocabStore(tmp_path / "vocab.json"),
    )
    return TestClient(app)


def test_speed_to_edge_rate():
    assert speed_to_edge_rate(1.0) == "+0%"
    assert speed_to_edge_rate(0.75) == "-25%"
    assert speed_to_edge_rate(1.25) == "+25%"
    assert speed_to_edge_rate(0.1) == "-50%"
    assert speed_to_edge_rate(2.0) == "+50%"


def test_health_and_models(tmp_path: Path):
    with _make_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        data = health.json()
        assert data["status"] == "ok"
        assert data["ollama"]["connected"] is True
        assert data["default_model"] == "gemma4:e4b"

        models = client.get("/api/models")
        assert models.status_code == 200
        assert models.json()["pull_command"] == "ollama pull gemma4:e4b"


def test_chat_sse_stream_splits_card_cleanly(tmp_path: Path):
    with _make_client(tmp_path) as client:
        res = client.post(
            "/api/chat",
            json={"message": "What does trân trọng mean?", "think": True},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)
        names = [e[0] for e in events]
        assert "thinking" in names
        assert "token" in names
        assert "sentence" in names
        assert "card" in names
        assert names[-1] == "done"

        spoken = "".join(data["text"] for name, data in events if name == "token")
        assert "---CARD---" not in spoken
        assert "[[vi:trân trọng]]" in spoken

        card = next(data for name, data in events if name == "card")
        assert card["word"] == "trân trọng"
        assert card["register"] == "Formal"


def test_tts_bilingual_online_and_offline_fallback(tmp_path: Path):
    with _make_client(tmp_path, tts=FakeTTSOnline()) as client:
        res = client.post(
            "/api/tts/bilingual",
            json={"text": "Say [[vi:trân trọng]] warmly.", "speed": 0.75},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["engine"] == "edge-tts"
        assert [s["lang"] for s in payload["segments"]] == ["en", "vi", "en"]
        assert all(s["audio_b64"] for s in payload["segments"])

    with _make_client(tmp_path, tts=FakeTTSOffline()) as client:
        res = client.post(
            "/api/tts/bilingual",
            json={"text": "Say [[vi:trân trọng]] warmly."},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["engine"] == "browser-fallback"
        assert [s["lang"] for s in payload["segments"]] == ["en", "vi", "en"]

        single = client.post("/api/tts", json={"text": "trân trọng", "lang": "vi"})
        assert single.status_code == 503
        assert single.json()["engine"] == "browser-fallback"


def test_vocab_crud_and_deduplication(tmp_path: Path):
    with _make_client(tmp_path) as client:
        assert client.get("/api/vocab").json()["count"] == 0

        r1 = client.post(
            "/api/vocab",
            json={"word": "Trân trọng", "meaning": "to respect deeply"},
        )
        assert r1.status_code == 201
        first_id = r1.json()["id"]

        # Saving same word with different casing/spacing updates instead of duplicating
        r2 = client.post(
            "/api/vocab",
            json={"word": "  trân trọng  ", "meaning": "to cherish and respect deeply"},
        )
        assert r2.status_code == 201
        assert r2.json()["id"] == first_id

        listed = client.get("/api/vocab").json()
        assert listed["count"] == 1
        assert listed["items"][0]["meaning"] == "to cherish and respect deeply"

        deleted = client.delete(f"/api/vocab/{first_id}")
        assert deleted.status_code == 200
        assert client.get("/api/vocab").json()["count"] == 0

        missing = client.delete(f"/api/vocab/{first_id}")
        assert missing.status_code == 404


def test_tts_voice_failover_retries_alternate_voice(tmp_path: Path):
    attempted = []

    class FailFirstViVoice(TTSService):
        async def _fetch_edge_audio(self, text: str, voice: str, rate: str) -> bytes:
            attempted.append(voice)
            if voice == "vi-VN-HoaiMyNeural":
                raise RuntimeError("ConnectionClosedBeforeAudio")
            return f"OK:{voice}:{text}".encode("utf-8")

    with _make_client(tmp_path, tts=FailFirstViVoice()) as client:
        res = client.post(
            "/api/tts/bilingual",
            json={"text": "Say [[vi:trân trọng]] gently."},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["engine"] == "edge-tts"
        assert "vi-VN-HoaiMyNeural" in attempted
        assert "vi-VN-NamMinhNeural" in attempted
