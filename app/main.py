"""FastAPI application entry point for the Gemma 4 Voiced Vietnamese-to-English Tutor."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import AVAILABLE_VOICES, PROJECT_ROOT, Settings
from app.ollama_client import OllamaClient, OllamaConnectionError
from app.parser import StreamSplitter, strip_thinking_tags
from app.prompts import build_system_prompt
from app.tts import TTSService, TTSUnavailableError
from app.vocab_store import VocabStore

WEB_DIR = PROJECT_ROOT / "web"


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatHistoryItem] = Field(default_factory=list)
    model: Optional[str] = None
    dialect: Literal["northern", "southern", "both"] = "both"
    mode: Literal["explain", "compare", "conversation", "quiz"] = "explain"
    think: bool = False


class SingleTTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)
    lang: Literal["en", "vi"] = "vi"
    voice: Optional[str] = None
    speed: float = Field(default=1.0, ge=0.5, le=1.5)


class BilingualTTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2400)
    en_voice: Optional[str] = None
    vi_voice: Optional[str] = None
    speed: float = Field(default=1.0, ge=0.5, le=1.5)


class VocabExample(BaseModel):
    vi: str = ""
    en: str = ""


class VocabSaveRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=200)
    syllables: str = ""
    ipa_hint: str = ""
    part_of_speech: str = ""
    literal: str = ""
    meaning: str = Field(..., min_length=1, max_length=1000)
    register: str = "Neutral"
    examples: list[VocabExample] = Field(default_factory=list)
    tip: str = ""


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    settings: Optional[Settings] = None,
    ollama_client: Optional[OllamaClient] = None,
    tts_service: Optional[TTSService] = None,
    vocab_store: Optional[VocabStore] = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_ollama = ollama_client is None
        app.state.settings = cfg
        app.state.ollama = ollama_client or OllamaClient(
            base_url=cfg.ollama_base_url,
            default_model=cfg.default_model,
        )
        app.state.tts = tts_service or TTSService()
        app.state.vocab = vocab_store or VocabStore(cfg.data_dir / "vocab.json")
        try:
            yield
        finally:
            if owned_ollama:
                await app.state.ollama.aclose()

    app = FastAPI(
        title="Cô An — Gemma 4 Vietnamese-to-English Voice Tutor",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        ollama_state = await request.app.state.ollama.list_models()
        return {
            "status": "ok",
            "ollama": ollama_state,
            "default_model": cfg.default_model,
            "default_voices": {"en": cfg.en_voice, "vi": cfg.vi_voice},
            "voices": AVAILABLE_VOICES,
            "vocab_count": len(request.app.state.vocab.list_items()),
        }

    @app.get("/api/models")
    async def models(request: Request) -> dict[str, Any]:
        info = await request.app.state.ollama.list_models()
        info["pull_command"] = f"ollama pull {cfg.default_model}"
        return info

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
        ollama: OllamaClient = request.app.state.ollama
        vocab: VocabStore = request.app.state.vocab

        selected_model = (payload.model or cfg.default_model).strip()
        saved_words = (
            [item["word"] for item in vocab.list_items()] if payload.mode == "quiz" else None
        )
        system_prompt = build_system_prompt(
            dialect=payload.dialect,
            mode=payload.mode,
            vocab_words=saved_words,
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for item in payload.history[-16:]:
            messages.append({"role": item.role, "content": item.content})
        messages.append({"role": "user", "content": payload.message.strip()})

        async def event_stream() -> AsyncIterator[str]:
            splitter = StreamSplitter()
            raw_thinking_seen = False
            stats: dict[str, Any] = {}

            try:
                async for chunk in ollama.stream_chat(
                    model=selected_model,
                    messages=messages,
                    think=payload.think,
                ):
                    ctype = chunk["type"]
                    if ctype == "thinking":
                        if payload.think:
                            raw_thinking_seen = True
                            yield _sse_event("thinking", {"text": chunk["text"]})
                    elif ctype == "content":
                        safe_content = strip_thinking_tags(chunk["text"])
                        if not safe_content:
                            continue
                        split_res = splitter.feed(safe_content)
                        if split_res.token:
                            yield _sse_event("token", {"text": split_res.token})
                        for sentence in split_res.sentences:
                            yield _sse_event("sentence", {"text": sentence})
                    elif ctype == "done":
                        stats = {
                            "model": chunk.get("model", selected_model),
                            "eval_count": chunk.get("eval_count"),
                            "total_duration": chunk.get("total_duration"),
                        }

                final_res, card = splitter.finalize()
                if final_res.token:
                    yield _sse_event("token", {"text": final_res.token})
                for sentence in final_res.sentences:
                    yield _sse_event("sentence", {"text": sentence})
                if card is not None:
                    yield _sse_event("card", card)

                yield _sse_event(
                    "done",
                    {
                        **stats,
                        "model": stats.get("model", selected_model),
                        "has_card": card is not None,
                        "has_thinking": raw_thinking_seen,
                    },
                )
            except OllamaConnectionError as exc:
                yield _sse_event("error", {"message": str(exc), "kind": "ollama"})
            except Exception as exc:
                yield _sse_event("error", {"message": f"Unexpected tutor error: {exc}", "kind": "server"})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/tts")
    async def tts_single(payload: SingleTTSRequest, request: Request) -> Response:
        tts: TTSService = request.app.state.tts
        voice = payload.voice or (cfg.vi_voice if payload.lang == "vi" else cfg.en_voice)
        try:
            audio = await tts.synthesize_segment(
                text=payload.text,
                voice=voice,
                speed=payload.speed,
            )
            return Response(content=audio, media_type="audio/mpeg")
        except TTSUnavailableError as exc:
            return JSONResponse(
                status_code=503,
                content={"engine": "browser-fallback", "error": str(exc)},
            )

    @app.post("/api/tts/bilingual")
    async def tts_bilingual(payload: BilingualTTSRequest, request: Request) -> dict[str, Any]:
        tts: TTSService = request.app.state.tts
        return await tts.synthesize_bilingual(
            text=payload.text,
            en_voice=payload.en_voice or cfg.en_voice,
            vi_voice=payload.vi_voice or cfg.vi_voice,
            speed=payload.speed,
        )

    @app.get("/api/vocab")
    async def list_vocab(request: Request) -> dict[str, Any]:
        items = request.app.state.vocab.list_items()
        return {"items": items, "count": len(items)}

    @app.post("/api/vocab", status_code=201)
    async def save_vocab(payload: VocabSaveRequest, request: Request) -> dict[str, Any]:
        try:
            entry = request.app.state.vocab.save_item(payload.model_dump())
            return entry
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/vocab/{item_id}")
    async def delete_vocab(item_id: str, request: Request) -> dict[str, Any]:
        deleted = request.app.state.vocab.delete_item(item_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Vocabulary entry not found.")
        return {"deleted": True, "id": item_id}

    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    return app


app = create_app()
