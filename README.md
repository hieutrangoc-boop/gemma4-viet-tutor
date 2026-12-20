# Cô An — Voiced Vietnamese-to-English Tutor (Ollama + Gemma 4)

A warm, local-first voiced language tutor that explains Vietnamese words, phrases, tones, literal roots, and cultural nuance **in English**—powered by [Ollama](https://ollama.com) and **Gemma 4** (`gemma4:e4b` default), paired with bilingual neural text-to-speech (`edge-tts`) and an automatic offline browser speech fallback.

---

## Quick Start (3 Steps)

1. **Install Ollama and pull Gemma 4**
   ```bash
   ollama pull gemma4:e4b
   ```
   *(Make sure Ollama is running via the desktop app or `ollama serve`.)*

2. **Clone this repository**
   ```bash
   git clone https://github.com/hieutrangoc-boop/gemma4-viet-tutor.git
   cd gemma4-viet-tutor
   ```

3. **Launch the tutor**
   ```bash
   chmod +x start.sh
   ./start.sh
   ```
   Open **http://127.0.0.1:8000** in Chrome, Edge, or Safari for microphone voice input.

---

## Choosing a Gemma 4 Model Tag

You can switch between any model installed in Ollama directly from the **Settings** modal inside the app (auto-detected from `/api/tags`, prioritizing `gemma4*` models).

| Tag | Approx. RAM / VRAM | Best for |
| --- | --- | --- |
| `gemma4:e2b` | ~6–9 GB | Fastest replies on lighter laptops |
| **`gemma4:e4b`** *(default)* | ~8–11 GB | Balanced speed & Vietnamese nuance |
| `gemma4:12b` | ~10–16 GB | Richer explanations & idioms |
| `gemma4:26b` / `gemma4:31b` | ~20–32 GB | Maximum depth on workstations |

By default, requests pass `"think": false` to Ollama's native `/api/chat` endpoint for crisp conversational latency. Toggle **Deep Reasoning mode** in Settings when you want Gemma 4's step-by-step reasoning shown inside a collapsible panel (kept out of spoken audio).

---

## Features

- **Bilingual Neural Voices (`edge-tts`)**: Switches automatically between a natural English voice (`en-US-AvaMultilingualNeural`, `en-US-AndrewMultilingualNeural`, or `en-US-JennyNeural`) for explanations and a native Vietnamese voice (`vi-VN-HoaiMyNeural` or `vi-VN-NamMinhNeural`) for every `[[vi:...]]` word and phrase.
- **Offline Browser Fallback**: If Edge-TTS cannot be reached or you lose internet access, playback automatically switches to `window.speechSynthesis` (selecting `vi-VN` and `en-US` voices per segment).
- **Low-Latency Sentence Streaming**: Completed sentences stream over SSE and begin synthesizing/playing before the full answer finishes, while structured Word Cards render separately without leaking markers into speech.
- **EN / VI Voice Input**: Push-to-talk (click Mic or hold **Space**), switch recognition between **Listen: EN** (*"What does trân trọng mean?"*) and **Listen: VI** (speak the Vietnamese word directly), or enable **Hands-free** mode (pauses mic while the tutor speaks to prevent echo).
- **North / South / Both Dialect Focus**: Adjusts tone and pronunciation tips for Northern (Hanoi), Southern (Saigon), or both accents.
- **Tutor Modes**: **Explain** individual words, **Compare** nuanced synonyms (`biết` vs `hiểu`), **Chat** freely, or run a **Voice Flashcard Quiz** from your saved deck.
- **Structured Word Breakdown Cards**: Displays headword, **🔊 Normal** and **0.75× Slow** pronunciation buttons, syllable/tone breakdown, IPA hint, literal roots, natural meaning, register badge, clickable bilingual example sentences, and nuance tip.
- **Local Vocabulary Notebook**: Save cards locally to `data/vocab.json`, search them, replay at normal or slow speed, delete entries, or kick off a voice quiz.

---

## Configuration

Copy `.env.example` to `.env` (optional) or pass environment variables:

```bash
OLLAMA_BASE_URL=http://localhost:11434
DEFAULT_MODEL=gemma4:e4b
EN_VOICE=en-US-AvaMultilingualNeural
VI_VOICE=vi-VN-HoaiMyNeural
HOST=127.0.0.1
PORT=8000
DATA_DIR=./data
```

---

## Running Tests

```bash
.venv/bin/pytest -v
```

Tests cover bilingual tag parsing & quoted Vietnamese diacritic detection, `StreamSplitter` across arbitrary chunk boundaries, mocked Ollama native API streaming (including `think: false` and HTTP 400 fallback), FastAPI SSE endpoints, Edge-TTS mocking & offline fallback, and local Vocabulary Notebook CRUD.
