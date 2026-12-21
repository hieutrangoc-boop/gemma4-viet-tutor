"""Application configuration and curated Edge-TTS voice presets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

AVAILABLE_VOICES: dict[str, list[dict[str, str]]] = {
    "en": [
        {
            "id": "en-US-AvaMultilingualNeural",
            "label": "Ava (US Female · Multilingual)",
        },
        {
            "id": "en-US-AndrewMultilingualNeural",
            "label": "Andrew (US Male · Multilingual)",
        },
        {
            "id": "en-US-JennyNeural",
            "label": "Jenny (US Female · Clear)",
        },
    ],
    "vi": [
        {
            "id": "vi-VN-HoaiMyNeural",
            "label": "Hoài My (Vietnamese Female)",
        },
        {
            "id": "vi-VN-NamMinhNeural",
            "label": "Nam Minh (Vietnamese Male)",
        },
    ],
}


def _read_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser so no extra dependency is required."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    default_model: str
    en_voice: str
    vi_voice: str
    host: str
    port: int
    data_dir: Path

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> "Settings":
        file_vals = _read_dotenv(env_file or (PROJECT_ROOT / ".env"))

        def get(key: str, default: str) -> str:
            return os.environ.get(key) or file_vals.get(key) or default

        raw_data_dir = Path(get("DATA_DIR", "./data"))
        data_dir = (
            raw_data_dir if raw_data_dir.is_absolute() else (PROJECT_ROOT / raw_data_dir)
        ).resolve()

        return cls(
            ollama_base_url=get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            default_model=get("DEFAULT_MODEL", "gemma4:e4b"),
            en_voice=get("EN_VOICE", "en-US-AvaMultilingualNeural"),
            vi_voice=get("VI_VOICE", "vi-VN-HoaiMyNeural"),
            host=get("HOST", "127.0.0.1"),
            port=int(get("PORT", "8000")),
            data_dir=data_dir,
        )
