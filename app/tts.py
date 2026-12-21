"""Bilingual neural text-to-speech via edge-tts with LRU cache and graceful fallback."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from typing import Any, Optional

from app.parser import SpeechSegment, split_bilingual_segments


class TTSUnavailableError(RuntimeError):
    """Raised when edge-tts cannot synthesize audio (offline, blocked, or empty audio)."""


def speed_to_edge_rate(speed: float) -> str:
    """Convert a playback speed multiplier (0.5–1.5) to edge-tts rate string (e.g. '-25%')."""
    clamped = max(0.5, min(1.5, float(speed)))
    pct = round((clamped - 1.0) * 100)
    return f"{pct:+d}%"


FALLBACK_VOICES: dict[str, list[str]] = {
    "vi-VN-HoaiMyNeural": ["vi-VN-NamMinhNeural"],
    "vi-VN-NamMinhNeural": ["vi-VN-HoaiMyNeural"],
    "en-US-AvaMultilingualNeural": ["en-US-AndrewMultilingualNeural", "en-US-JennyNeural"],
    "en-US-AndrewMultilingualNeural": ["en-US-AvaMultilingualNeural", "en-US-JennyNeural"],
    "en-US-JennyNeural": ["en-US-AvaMultilingualNeural"],
}


class TTSService:
    """Edge-TTS synthesizer with bounded in-memory LRU cache."""

    def __init__(self, max_cache_size: int = 128, timeout_seconds: float = 8.0) -> None:
        self._max_cache_size = max_cache_size
        self._timeout_seconds = timeout_seconds
        self._cache: OrderedDict[tuple[str, str, str], bytes] = OrderedDict()

    def _get_cached(self, key: tuple[str, str, str]) -> Optional[bytes]:
        if key not in self._cache:
            return None
        self._cache.move_to_end(key)
        return self._cache[key]

    def _set_cached(self, key: tuple[str, str, str], audio: bytes) -> None:
        self._cache[key] = audio
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_cache_size:
            self._cache.popitem(last=False)

    async def _fetch_edge_audio(self, text: str, voice: str, rate: str) -> bytes:
        try:
            import edge_tts
        except ImportError as exc:
            raise TTSUnavailableError("edge-tts package is not installed.") from exc

        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])
        return b"".join(chunks)

    async def synthesize_segment(self, text: str, voice: str, speed: float = 1.0) -> bytes:
        """Synthesize a single-language audio clip as MP3 bytes, trying alternate same-locale voices if needed."""
        cleaned = text.strip()
        if not cleaned:
            raise TTSUnavailableError("Cannot synthesize empty text.")

        rate = speed_to_edge_rate(speed)
        candidates = [voice, *FALLBACK_VOICES.get(voice, [])]
        last_error: Optional[Exception] = None

        for candidate_voice in candidates:
            cache_key = (candidate_voice, rate, cleaned)
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached

            try:
                audio = await asyncio.wait_for(
                    self._fetch_edge_audio(cleaned, candidate_voice, rate),
                    timeout=self._timeout_seconds,
                )
            except asyncio.TimeoutError as exc:
                last_error = TTSUnavailableError(
                    f"Edge-TTS timed out after {self._timeout_seconds:.0f}s for {candidate_voice}."
                )
                continue
            except TTSUnavailableError as exc:
                last_error = exc
                continue
            except Exception as exc:
                last_error = TTSUnavailableError(f"Edge-TTS synthesis failed ({candidate_voice}): {exc}")
                continue

            if not audio:
                last_error = TTSUnavailableError(f"Edge-TTS returned empty audio for {candidate_voice}.")
                continue

            self._set_cached(cache_key, audio)
            return audio

        raise last_error or TTSUnavailableError("Edge-TTS synthesis failed.")

    async def synthesize_bilingual(
        self,
        text: str,
        en_voice: str,
        vi_voice: str,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        """Synthesize mixed EN/VI text into ordered MP3 segments, or return browser fallback."""
        segments: list[SpeechSegment] = split_bilingual_segments(text)
        if not segments:
            return {"engine": "edge-tts", "segments": []}

        async def _synth_one(seg: SpeechSegment) -> dict[str, str]:
            voice = vi_voice if seg.lang == "vi" else en_voice
            audio = await self.synthesize_segment(seg.text, voice=voice, speed=speed)
            return {
                "lang": seg.lang,
                "text": seg.text,
                "audio_b64": base64.b64encode(audio).decode("ascii"),
                "mime": "audio/mpeg",
            }

        try:
            results = await asyncio.gather(*(_synth_one(seg) for seg in segments))
            return {"engine": "edge-tts", "segments": list(results)}
        except TTSUnavailableError as exc:
            return {
                "engine": "browser-fallback",
                "fallback_reason": str(exc),
                "segments": [{"lang": seg.lang, "text": seg.text} for seg in segments],
            }
