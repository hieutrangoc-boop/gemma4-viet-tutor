"""Tests for bilingual segmentation, thinking-tag cleanup, word cards, and StreamSplitter."""

from app.parser import (
    SpeechSegment,
    StreamSplitter,
    clean_for_speech,
    parse_word_card,
    split_bilingual_segments,
    strip_thinking_tags,
)


def test_strip_thinking_tags():
    raw = "<think>internal reasoning</think>Hello <|channel>thought\nsecret\n<channel|>world!"
    assert strip_thinking_tags(raw) == "Hello world!"
    assert strip_thinking_tags("Start <think>unclosed reasoning") == "Start "


def test_clean_for_speech_removes_markdown():
    raw = "### Meaning\n**Great** word — see [docs](https://example.com) and `trân trọng`."
    cleaned = clean_for_speech(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "###" not in cleaned
    assert "https://example.com" not in cleaned
    assert "docs" in cleaned


def test_split_bilingual_explicit_tags():
    text = "The phrase [[vi:trân trọng]] means to deeply value or respect someone. Try [[vi:Tôi rất trân trọng sự giúp đỡ của bạn.]]."
    segments = split_bilingual_segments(text)
    assert segments == [
        SpeechSegment(lang="en", text="The phrase"),
        SpeechSegment(lang="vi", text="trân trọng"),
        SpeechSegment(lang="en", text="means to deeply value or respect someone. Try"),
        SpeechSegment(lang="vi", text="Tôi rất trân trọng sự giúp đỡ của bạn."),
    ]


def test_split_bilingual_heuristic_quoted_vietnamese():
    text = 'People often say "ngại quá" when they feel shy or apologetic, unlike "hello".'
    segments = split_bilingual_segments(text)
    assert segments == [
        SpeechSegment(lang="en", text="People often say"),
        SpeechSegment(lang="vi", text="ngại quá"),
        SpeechSegment(lang="en", text='when they feel shy or apologetic, unlike "hello".'),
    ]


def test_split_bilingual_drops_punctuation_only_and_merges():
    text = "[[vi:trân]] ... [[vi:trọng]] , !"
    segments = split_bilingual_segments(text)
    assert segments == [SpeechSegment(lang="vi", text="trân trọng")]


def test_parse_word_card_clean_and_fenced():
    raw_fenced = """```json
    {
      "word": "bức xúc",
      "syllables": "bức (sắc) · xúc (sắc)",
      "ipa_hint": "buk suk",
      "part_of_speech": "adjective",
      "literal": "oppressed · touched",
      "meaning": "deeply frustrated or indignant",
      "register": "Neutral",
      "examples": [{"vi": "Tôi rất bức xúc.", "en": "I am very frustrated."}],
      "tip": "Common in news and everyday complaints."
    }
    ```"""
    card = parse_word_card(raw_fenced)
    assert card is not None
    assert card["word"] == "bức xúc"
    assert card["examples"] == [{"vi": "Tôi rất bức xúc.", "en": "I am very frustrated."}]


def test_parse_word_card_malformed_returns_none():
    assert parse_word_card("not json at all") is None
    assert parse_word_card("{bad json}") is None
    assert parse_word_card('{"word": "only word"}') is None


def test_stream_splitter_mid_marker_and_open_vi_tag():
    full = (
        "The word [[vi:bức xúc. nghe]] means frustrated! "
        "It uses two sharp rising tones.\n\n"
        "---CARD---\n"
        '{"word": "bức xúc", "meaning": "frustrated", "examples": []}'
    )

    # Feed 2 characters at a time to stress lookahead and mid-marker boundaries
    splitter = StreamSplitter()
    tokens = []
    sentences = []
    for i in range(0, len(full), 2):
        res = splitter.feed(full[i : i + 2])
        if res.token:
            tokens.append(res.token)
        sentences.extend(res.sentences)

    final_res, card = splitter.finalize()
    if final_res.token:
        tokens.append(final_res.token)
    sentences.extend(final_res.sentences)

    spoken_text = "".join(tokens)
    assert "---CARD---" not in spoken_text
    assert '{"word"' not in spoken_text
    # Ensure [[vi:bức xúc. nghe]] was NOT split at the period inside the tag
    assert any("[[vi:bức xúc. nghe]]" in s for s in sentences)
    assert card is not None
    assert card["word"] == "bức xúc"
    assert card["meaning"] == "frustrated"


def test_stream_splitter_without_card():
    splitter = StreamSplitter()
    r1 = splitter.feed("Hello learner. How can I help you with [[vi:tâm sự]]?")
    r2, card = splitter.finalize()
    all_text = r1.token + r2.token
    all_sentences = r1.sentences + r2.sentences
    assert card is None
    assert "[[vi:tâm sự]]" in all_text
    assert len(all_sentences) == 2
