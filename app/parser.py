"""Bilingual text segmentation, thinking-tag cleanup, word-card parsing, and stream splitting."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal, Optional

CARD_MARKER = "---CARD---"

# Matches [[vi:...]] spans (non-greedy, allows newlines inside just in case).
_VI_TAG_RE = re.compile(r"\[\[vi:\s*(.*?)\s*\]\]", re.DOTALL | re.IGNORECASE)

# Distinctive Vietnamese diacritic characters (excludes plain ASCII vowels).
_VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ"
    r"àáảãạằắẳẵặầấẩẫậ"
    r"èéẻẽẹềếểễệ"
    r"ìíỉĩị"
    r"òóỏõọồốổỗộờớởỡợ"
    r"ùúủũụừứửữự"
    r"ỳýỷỹỵ"
    r"ÀÁẢÃẠẰẮẲẴẶẦẤẨẪẬ"
    r"ÈÉẺẼẸỀẾỂỄỆ"
    r"ÌÍỈĨỊ"
    r"ÒÓỎÕỌỒỐỔỖỘỜỚỞỠỢ"
    r"ÙÚỦŨỤỪỨỬỮỰ"
    r"ỲÝỶỸỴ]"
)

# Quoted phrases containing Vietnamese diacritics (fallback if LLM omits [[vi:...]]).
_QUOTED_VI_RE = re.compile(r'(["“”\'‘’])([^"“”\'‘’\n]{1,120}?)\1')

# Thinking block markers emitted by Gemma 4 / reasoning models.
_THINK_BLOCK_RE = re.compile(
    r"<think>.*?</think>|<\|channel>thought.*?<channel\|>",
    re.DOTALL | re.IGNORECASE,
)

# Unclosed thinking block at end of a chunk/text.
_OPEN_THINK_RE = re.compile(r"<think>.*$|<\|channel>thought.*$", re.DOTALL | re.IGNORECASE)

# Markdown links: [label](url) -> label
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")

# Characters counted as speakable word content (Unicode letters/digits).
_WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)


@dataclass(frozen=True)
class SpeechSegment:
    lang: Literal["en", "vi"]
    text: str


def strip_thinking_tags(text: str) -> str:
    """Remove `<think>...</think>` and `<|channel>thought...<channel|>` blocks."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _OPEN_THINK_RE.sub("", cleaned)
    return cleaned


def clean_for_speech(text: str) -> str:
    """Strip markdown styling and normalize whitespace for clean TTS synthesis."""
    s = strip_thinking_tags(text)
    s = _MD_LINK_RE.sub(r"\1", s)
    # Remove heading markers, emphasis markers, backticks, and stray list bullets.
    s = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", s)
    s = re.sub(r"(?m)^\s*[-*•]\s+", "", s)
    s = re.sub(r"[*_`~]+", "", s)
    # Collapse leftover empty brackets/whitespace.
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _split_quoted_vietnamese(text: str) -> list[SpeechSegment]:
    """Heuristic fallback: detect quoted phrases with Vietnamese diacritics inside English prose."""
    segments: list[SpeechSegment] = []
    pos = 0
    for match in _QUOTED_VI_RE.finditer(text):
        inner = match.group(2).strip()
        if not inner or not _VI_DIACRITIC_RE.search(inner):
            continue
        before = text[pos : match.start()]
        if before:
            segments.append(SpeechSegment(lang="en", text=before))
        segments.append(SpeechSegment(lang="vi", text=inner))
        pos = match.end()
    tail = text[pos:]
    if tail:
        segments.append(SpeechSegment(lang="en", text=tail))
    return segments


def _normalize_segment_text(text: str) -> str:
    s = clean_for_speech(text)
    # Trim stray outer punctuation that sounds awkward alone in TTS.
    s = s.strip(" \t\r\n,;:-–—")
    return s


def split_bilingual_segments(text: str) -> list[SpeechSegment]:
    """Split bilingual tutor text into ordered English and Vietnamese TTS segments.

    Handles explicit `[[vi:...]]` tags first, then falls back to detecting quoted phrases
    with Vietnamese-specific diacritics in English segments. Adjacent same-language segments
    are merged, and empty or punctuation-only fragments are dropped.
    """
    if not text:
        return []

    source = strip_thinking_tags(text)
    raw_segments: list[SpeechSegment] = []
    pos = 0

    for match in _VI_TAG_RE.finditer(source):
        before = source[pos : match.start()]
        if before:
            raw_segments.extend(_split_quoted_vietnamese(before))
        vi_text = match.group(1).strip()
        if vi_text:
            raw_segments.append(SpeechSegment(lang="vi", text=vi_text))
        pos = match.end()

    remainder = source[pos:]
    if remainder:
        raw_segments.extend(_split_quoted_vietnamese(remainder))

    merged: list[SpeechSegment] = []
    for seg in raw_segments:
        cleaned = _normalize_segment_text(seg.text)
        if not cleaned or not _WORD_CHAR_RE.search(cleaned):
            continue
        if merged and merged[-1].lang == seg.lang:
            merged[-1] = SpeechSegment(lang=seg.lang, text=f"{merged[-1].text} {cleaned}")
        else:
            merged.append(SpeechSegment(lang=seg.lang, text=cleaned))

    return merged


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def parse_word_card(raw_card_text: str) -> Optional[dict]:
    """Parse and normalize a structured Word Card JSON block safely without raising."""
    if not raw_card_text:
        return None

    cleaned = _strip_code_fences(strip_thinking_tags(raw_card_text))
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        data = json.loads(cleaned[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None

    if not isinstance(data, dict):
        return None

    word = str(data.get("word") or "").strip()
    meaning = str(data.get("meaning") or "").strip()
    if not word or not meaning:
        return None

    raw_examples = data.get("examples")
    examples: list[dict[str, str]] = []
    if isinstance(raw_examples, list):
        for ex in raw_examples:
            if isinstance(ex, dict):
                vi = str(ex.get("vi") or "").strip()
                en = str(ex.get("en") or "").strip()
                if vi or en:
                    examples.append({"vi": vi, "en": en})

    return {
        "word": word,
        "syllables": str(data.get("syllables") or "").strip(),
        "ipa_hint": str(data.get("ipa_hint") or "").strip(),
        "part_of_speech": str(data.get("part_of_speech") or "").strip(),
        "literal": str(data.get("literal") or "").strip(),
        "meaning": meaning,
        "register": str(data.get("register") or "Neutral").strip(),
        "examples": examples,
        "tip": str(data.get("tip") or "").strip(),
    }


@dataclass(frozen=True)
class StreamSplitResult:
    token: str
    sentences: list[str]


class StreamSplitter:
    """Stateful splitter separating spoken tutor text from the trailing `---CARD---` JSON block.

    Maintains a lookahead tail buffer larger than `len(CARD_MARKER)` so the marker never
    leaks into streamed UI tokens or TTS sentences even when split across chunks. Also
    avoids splitting sentences inside an open `[[vi:...` tag.
    """

    def __init__(self, marker: str = CARD_MARKER, lookahead: Optional[int] = None) -> None:
        self.marker = marker
        self.lookahead = max(lookahead or (len(marker) + 4), len(marker))
        self._pending = ""
        self._sentence_buf = ""
        self._in_card = False
        self._card_buf = ""

    @property
    def in_card(self) -> bool:
        return self._in_card

    def _emit_spoken(self, text: str) -> list[str]:
        if not text:
            return []
        self._sentence_buf += text
        return self._extract_complete_sentences()

    def _in_open_vi_tag(self, s: str, upto: int) -> bool:
        """Return True if index `upto` lies inside an unclosed `[[vi:...` tag."""
        prefix = s[:upto]
        last_open = prefix.rfind("[[")
        if last_open == -1:
            return False
        last_close = prefix.rfind("]]")
        return last_open > last_close

    def _extract_complete_sentences(self) -> list[str]:
        sentences: list[str] = []
        search_from = 0
        while True:
            match = re.search(r"([.!?]+(?:\s+|$)|\n+)", self._sentence_buf[search_from:])
            if not match:
                break
            split_end = search_from + match.end()
            sep = match.group(1)

            # Avoid splitting on trailing punctuation with no whitespace yet unless newline.
            if "\n" not in sep and split_end == len(self._sentence_buf):
                break

            # Never break inside an open [[vi:...]] tag.
            if self._in_open_vi_tag(self._sentence_buf, split_end):
                search_from = split_end
                continue

            candidate = self._sentence_buf[:split_end].strip()
            if candidate:
                sentences.append(candidate)
            self._sentence_buf = self._sentence_buf[split_end:]
            search_from = 0

        return sentences

    def feed(self, chunk: str) -> StreamSplitResult:
        """Feed a streamed content delta and return safe spoken token + completed sentences."""
        if not chunk:
            return StreamSplitResult(token="", sentences=[])

        if self._in_card:
            self._card_buf += chunk
            return StreamSplitResult(token="", sentences=[])

        self._pending += chunk

        marker_idx = self._pending.find(self.marker)
        if marker_idx != -1:
            spoken = self._pending[:marker_idx]
            self._card_buf = self._pending[marker_idx + len(self.marker) :]
            self._pending = ""
            self._in_card = True
            sentences = self._emit_spoken(spoken)
            # Flush any final spoken sentence before the card block right away.
            final_tail = self._sentence_buf.strip()
            if final_tail:
                sentences.append(final_tail)
                self._sentence_buf = ""
            return StreamSplitResult(token=spoken, sentences=sentences)

        if len(self._pending) <= self.lookahead:
            return StreamSplitResult(token="", sentences=[])

        safe_len = len(self._pending) - self.lookahead
        safe_text = self._pending[:safe_len]
        self._pending = self._pending[safe_len:]

        # Keep an open `[[` fragment buffered inside token emission so partial tags look tidy
        # if needed; wait — actually keep raw text intact so UI can reconstruct smoothly while
        # sentences never split inside `[[vi:...]]`.
        sentences = self._emit_spoken(safe_text)
        return StreamSplitResult(token=safe_text, sentences=sentences)

    def finalize(self) -> tuple[StreamSplitResult, Optional[dict]]:
        """Flush remaining buffers at end of stream and return parsed Word Card if any."""
        if self._in_card:
            card = parse_word_card(self._card_buf)
            return StreamSplitResult(token="", sentences=[]), card

        flushed = self._pending
        self._pending = ""
        # Double-check in case marker appeared precisely at stream end.
        marker_idx = flushed.find(self.marker)
        if marker_idx != -1:
            spoken = flushed[:marker_idx]
            self._card_buf = flushed[marker_idx + len(self.marker) :]
            self._in_card = True
            sentences = self._emit_spoken(spoken)
            tail = self._sentence_buf.strip()
            if tail:
                sentences.append(tail)
                self._sentence_buf = ""
            return StreamSplitResult(token=spoken, sentences=sentences), parse_word_card(
                self._card_buf
            )

        sentences = self._emit_spoken(flushed)
        tail = self._sentence_buf.strip()
        if tail:
            sentences.append(tail)
            self._sentence_buf = ""
        return StreamSplitResult(token=flushed, sentences=sentences), None
