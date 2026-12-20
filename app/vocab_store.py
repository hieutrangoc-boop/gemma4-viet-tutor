"""Thread-safe local JSON persistence for the learner's Vocabulary Notebook."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _normalize_word_key(word: str) -> str:
    return " ".join(word.strip().lower().split())


class VocabStore:
    """Stores saved Vietnamese Word Cards in a local JSON file with atomic writes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_unlocked(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return raw if isinstance(raw, list) else []

    def _write_unlocked(self, items: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=".vocab_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(items, fh, ensure_ascii=False, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def list_items(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_unlocked()

    def save_item(self, card: dict[str, Any]) -> dict[str, Any]:
        """Insert or update a word card deduplicated by normalized Vietnamese word."""
        word = str(card.get("word") or "").strip()
        if not word:
            raise ValueError("Word card must include a non-empty `word`.")

        now_iso = datetime.now(timezone.utc).isoformat()
        target_key = _normalize_word_key(word)

        raw_examples = card.get("examples")
        examples: list[dict[str, str]] = []
        if isinstance(raw_examples, list):
            for ex in raw_examples:
                if isinstance(ex, dict):
                    vi = str(ex.get("vi") or "").strip()
                    en = str(ex.get("en") or "").strip()
                    if vi or en:
                        examples.append({"vi": vi, "en": en})

        with self._lock:
            items = self._read_unlocked()
            existing_idx = next(
                (i for i, item in enumerate(items) if _normalize_word_key(str(item.get("word", ""))) == target_key),
                None,
            )

            entry = {
                "id": items[existing_idx]["id"] if existing_idx is not None else uuid.uuid4().hex[:12],
                "word": word,
                "syllables": str(card.get("syllables") or "").strip(),
                "ipa_hint": str(card.get("ipa_hint") or "").strip(),
                "part_of_speech": str(card.get("part_of_speech") or "").strip(),
                "literal": str(card.get("literal") or "").strip(),
                "meaning": str(card.get("meaning") or "").strip(),
                "register": str(card.get("register") or "Neutral").strip(),
                "examples": examples,
                "tip": str(card.get("tip") or "").strip(),
                "saved_at": now_iso,
            }

            if existing_idx is not None:
                items.pop(existing_idx)
            items.insert(0, entry)
            self._write_unlocked(items)
            return entry

    def delete_item(self, item_id: str) -> bool:
        with self._lock:
            items = self._read_unlocked()
            filtered = [item for item in items if item.get("id") != item_id]
            if len(filtered) == len(items):
                return False
            self._write_unlocked(filtered)
            return True
