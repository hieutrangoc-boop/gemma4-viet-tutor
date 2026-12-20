(() => {
  "use strict";

  const STORAGE_KEY = "co_an_tutor_prefs_v1";

  const DEFAULT_PREFS = {
    model: "gemma4:e4b",
    dialect: "both",
    mode: "explain",
    micLang: "en-US",
    enVoice: "en-US-AvaMultilingualNeural",
    viVoice: "vi-VN-HoaiMyNeural",
    speed: 1.0,
    autoSpeak: true,
    handsFree: false,
    think: false,
  };

  function loadPrefs() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return { ...DEFAULT_PREFS };
      return { ...DEFAULT_PREFS, ...JSON.parse(raw) };
    } catch {
      return { ...DEFAULT_PREFS };
    }
  }

  function savePrefs(prefs) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
    } catch {
      // Ignore storage quota errors
    }
  }

  const state = {
    prefs: loadPrefs(),
    history: [],
    vocab: [],
    ollama: { connected: false, models: [], has_default_model: false, default_model: "gemma4:e4b" },
    voices: {
      en: [
        { id: "en-US-AvaMultilingualNeural", label: "Ava (US Female · Multilingual)" },
        { id: "en-US-AndrewMultilingualNeural", label: "Andrew (US Male · Multilingual)" },
        { id: "en-US-JennyNeural", label: "Jenny (US Female · Clear)" },
      ],
      vi: [
        { id: "vi-VN-HoaiMyNeural", label: "Hoài My (Vietnamese Female)" },
        { id: "vi-VN-NamMinhNeural", label: "Nam Minh (Vietnamese Male)" },
      ],
    },
    isStreaming: false,
    isListening: false,
    isSpeaking: false,
    activeAbort: null,
    activeAudio: null,
    speechSessionId: 0,
    handsFreePending: false,
    spaceHeld: false,
  };

  // DOM helpers (safe creation — never use innerHTML with dynamic text)
  const $ = (id) => document.getElementById(id);

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [key, val] of Object.entries(attrs)) {
      if (val === null || val === undefined) continue;
      if (key === "class") {
        node.className = val;
      } else if (key === "text") {
        node.textContent = val;
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2), val);
      } else {
        node.setAttribute(key, String(val));
      }
    }
    for (const child of children) {
      if (child === null || child === undefined) continue;
      node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
    }
    return node;
  }

  function speakerIcon(size = 13) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", String(size));
    svg.setAttribute("height", String(size));
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2.1");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const poly = document.createElementNS(ns, "polygon");
    poly.setAttribute("points", "11 5 6 9 2 9 2 15 6 15 11 19 11 5");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M15.54 8.46a5 5 0 0 1 0 7.07");
    svg.appendChild(poly);
    svg.appendChild(path);
    return svg;
  }

  function showToast(message) {
    const region = $("toast-region");
    const toast = el("div", { class: "toast", text: message });
    region.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 2800);
  }

  // Element references
  const els = {
    brandHomeBtn: $("brand-home-btn"),
    ollamaStatusBtn: $("ollama-status-btn"),
    ollamaStatusLabel: $("ollama-status-label"),
    ollamaBanner: $("ollama-banner"),
    ollamaBannerTitle: $("ollama-banner-title"),
    ollamaBannerDesc: $("ollama-banner-desc"),
    ollamaBannerCmd: $("ollama-banner-cmd"),
    bannerSetupBtn: $("banner-setup-btn"),
    bannerRetryBtn: $("banner-retry-btn"),
    welcomeView: $("welcome-view"),
    heroVoiceOrb: $("hero-voice-orb"),
    heroOrbCaption: $("hero-orb-caption"),
    heroModelName: $("hero-model-name"),
    starterChips: $("starter-chips"),
    chatStream: $("chat-stream"),
    interimBar: $("interim-bar"),
    interimText: $("interim-text"),
    ttsNotice: $("tts-notice"),
    ttsNoticeText: $("tts-notice-text"),
    chatForm: $("chat-form"),
    micLangBtn: $("mic-lang-btn"),
    micLangLabel: $("mic-lang-label"),
    micBtn: $("mic-btn"),
    stopAudioBtn: $("stop-audio-btn"),
    chatInput: $("chat-input"),
    handsfreeBtn: $("handsfree-btn"),
    sendBtn: $("send-btn"),
    clearChatBtn: $("clear-chat-btn"),
    openNotebookBtn: $("open-notebook-btn"),
    closeNotebookBtn: $("close-notebook-btn"),
    notebookBackdrop: $("notebook-backdrop"),
    notebookDrawer: $("notebook-drawer"),
    notebookCount: $("notebook-count"),
    vocabSearch: $("vocab-search"),
    vocabList: $("vocab-list"),
    startQuizBtn: $("start-quiz-btn"),
    openSettingsBtn: $("open-settings-btn"),
    closeSettingsBtn: $("close-settings-btn"),
    settingsModal: $("settings-modal"),
    modalOllamaSummary: $("modal-ollama-summary"),
    modelSelect: $("model-select"),
    refreshModelsBtn: $("refresh-models-btn"),
    enVoiceSelect: $("en-voice-select"),
    viVoiceSelect: $("vi-voice-select"),
    speedRange: $("speed-range"),
    speedValue: $("speed-value"),
    autoSpeakToggle: $("auto-speak-toggle"),
    deepThinkToggle: $("deep-think-toggle"),
  };

  // --- Audio Queue Controller (Edge-TTS primary + Web Speech API fallback) ---
  class AudioQueue {
    constructor() {
      this.queue = [];
      this.playing = false;
      this.token = 0;
      this.browserVoices = [];
      this.loadBrowserVoices();
    }

    loadBrowserVoices() {
      if (!("speechSynthesis" in window)) return;
      const update = () => {
        this.browserVoices = window.speechSynthesis.getVoices() || [];
      };
      update();
      window.speechSynthesis.onvoiceschanged = update;
    }

    pickBrowserVoice(lang) {
      const prefix = lang === "vi" ? "vi" : "en";
      const exact = this.browserVoices.find((v) =>
        v.lang.toLowerCase().startsWith(prefix === "vi" ? "vi-vn" : "en-us")
      );
      if (exact) return exact;
      return this.browserVoices.find((v) => v.lang.toLowerCase().startsWith(prefix)) || null;
    }

    setSpeakingUI(active) {
      state.isSpeaking = active;
      els.stopAudioBtn.classList.toggle("hidden", !active);
      els.heroVoiceOrb.classList.toggle("speaking", active);
      if (!active && state.handsFreePending && state.prefs.handsFree && !state.isStreaming) {
        state.handsFreePending = false;
        setTimeout(() => {
          if (state.prefs.handsFree && !state.isSpeaking && !state.isStreaming) {
            speechCtrl.start();
          }
        }, 380);
      }
    }

    stop() {
      this.token += 1;
      this.queue = [];
      this.playing = false;
      state.handsFreePending = false;
      if (state.activeAudio) {
        try {
          state.activeAudio.pause();
          state.activeAudio.currentTime = 0;
        } catch {
          // ignore
        }
        state.activeAudio = null;
      }
      if ("speechSynthesis" in window) {
        try {
          window.speechSynthesis.cancel();
        } catch {
          // ignore
        }
      }
      this.setSpeakingUI(false);
    }

    enqueueBilingual(text, speedOverride = null, autoResumeHandsFree = false) {
      const cleaned = (text || "").trim();
      if (!cleaned) return;
      const myToken = this.token;
      const speed = speedOverride ?? state.prefs.speed;

      // Prefetch immediately so speech starts with minimal gap between sentences.
      const fetchPromise = fetch("/api/tts/bilingual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: cleaned,
          en_voice: state.prefs.enVoice,
          vi_voice: state.prefs.viVoice,
          speed,
        }),
      })
        .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
        .catch(() => ({
          engine: "browser-fallback",
          fallback_reason: "Local TTS endpoint unavailable",
          segments: this.clientSplitSegments(cleaned),
        }));

      this.queue.push({ fetchPromise, token: myToken, speed, autoResumeHandsFree });
      if (!this.playing) {
        this.drain();
      }
    }

    clientSplitSegments(text) {
      const segments = [];
      const re = /\[\[vi:\s*(.*?)\s*\]\]/gi;
      let pos = 0;
      let match;
      while ((match = re.exec(text)) !== null) {
        const before = text.slice(pos, match.index).replace(/[*_`~#]+/g, "").trim();
        if (before) segments.push({ lang: "en", text: before });
        const vi = match[1].trim();
        if (vi) segments.push({ lang: "vi", text: vi });
        pos = re.lastIndex;
      }
      const tail = text.slice(pos).replace(/[*_`~#]+/g, "").trim();
      if (tail) segments.push({ lang: "en", text: tail });
      return segments;
    }

    async drain() {
      this.playing = true;
      this.setSpeakingUI(true);

      while (this.queue.length > 0) {
        const item = this.queue.shift();
        if (item.token !== this.token) break;

        let payload;
        try {
          payload = await item.fetchPromise;
        } catch {
          continue;
        }
        if (item.token !== this.token) break;

        if (payload.engine === "browser-fallback") {
          els.ttsNotice.classList.remove("hidden");
          els.ttsNoticeText.textContent =
            "Offline voice mode: using your browser's built-in speech synthesis.";
          for (const seg of payload.segments || []) {
            if (item.token !== this.token) break;
            await this.playWithBrowserTTS(seg.text, seg.lang, item.speed, item.token);
          }
        } else {
          els.ttsNotice.classList.add("hidden");
          for (const seg of payload.segments || []) {
            if (item.token !== this.token) break;
            if (!seg.audio_b64) continue;
            await this.playBase64Audio(seg.audio_b64, seg.mime || "audio/mpeg", item.token);
          }
        }

        if (item.autoResumeHandsFree && this.queue.length === 0) {
          state.handsFreePending = true;
        }
      }

      this.playing = false;
      this.setSpeakingUI(false);
    }

    playBase64Audio(b64, mime, myToken) {
      return new Promise((resolve) => {
        if (myToken !== this.token) return resolve();
        const audio = new Audio(`data:${mime};base64,${b64}`);
        state.activeAudio = audio;
        const done = () => {
          if (state.activeAudio === audio) state.activeAudio = null;
          resolve();
        };
        audio.addEventListener("ended", done, { once: true });
        audio.addEventListener("error", done, { once: true });
        audio.play().catch((err) => {
          if (err && err.name === "NotAllowedError") {
            showToast("Click the play button on a message to enable browser audio.");
          }
          done();
        });
      });
    }

    playWithBrowserTTS(text, lang, speed, myToken) {
      return new Promise((resolve) => {
        if (myToken !== this.token || !("speechSynthesis" in window) || !text) {
          return resolve();
        }
        const utter = new SpeechSynthesisUtterance(text);
        utter.lang = lang === "vi" ? "vi-VN" : "en-US";
        utter.rate = Math.max(0.6, Math.min(1.4, speed || 1.0));
        const voice = this.pickBrowserVoice(lang);
        if (voice) utter.voice = voice;
        utter.onend = () => resolve();
        utter.onerror = () => resolve();
        try {
          window.speechSynthesis.speak(utter);
        } catch {
          resolve();
        }
      });
    }

    async speakWord(viText, speed = 1.0) {
      const text = (viText || "").trim();
      if (!text) return;
      this.stop();
      const myToken = this.token;
      this.setSpeakingUI(true);

      try {
        const res = await fetch("/api/tts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text,
            lang: "vi",
            voice: state.prefs.viVoice,
            speed,
          }),
        });
        if (!res.ok) throw new Error("TTS unavailable");
        const blob = await res.blob();
        if (myToken !== this.token) return;
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        state.activeAudio = audio;
        await new Promise((resolve) => {
          const done = () => {
            URL.revokeObjectURL(url);
            if (state.activeAudio === audio) state.activeAudio = null;
            resolve();
          };
          audio.addEventListener("ended", done, { once: true });
          audio.addEventListener("error", done, { once: true });
          audio.play().catch(done);
        });
        els.ttsNotice.classList.add("hidden");
      } catch {
        els.ttsNotice.classList.remove("hidden");
        els.ttsNoticeText.textContent =
          "Offline voice mode: using your browser's built-in speech synthesis.";
        await this.playWithBrowserTTS(text, "vi", speed, myToken);
      } finally {
        if (myToken === this.token) this.setSpeakingUI(false);
      }
    }
  }

  const audioQueue = new AudioQueue();

  // --- Speech Recognition Controller ---
  class SpeechController {
    constructor() {
      const Ctor = window.SpeechRecognition || window.webkitSpeechRecognition;
      this.supported = Boolean(Ctor);
      this.recognition = this.supported ? new Ctor() : null;
      this.finalTranscript = "";

      if (!this.supported) {
        els.micBtn.disabled = true;
        els.micBtn.title = "Voice input requires Chrome, Edge, or Safari — type below instead.";
        els.heroVoiceOrb.title = "Voice input not supported in this browser; type a word below.";
        els.heroOrbCaption.textContent =
          "Tip: type any Vietnamese word below (voice mic requires Chrome/Edge/Safari).";
        return;
      }

      this.recognition.continuous = false;
      this.recognition.interimResults = true;
      this.recognition.maxAlternatives = 1;

      this.recognition.onstart = () => {
        state.isListening = true;
        this.finalTranscript = "";
        els.micBtn.classList.add("listening");
        els.heroVoiceOrb.classList.add("listening");
        els.interimBar.classList.remove("hidden");
        els.interimText.textContent =
          state.prefs.micLang === "vi-VN" ? "Listening (Vietnamese)…" : "Listening (English)…";
      };

      this.recognition.onresult = (event) => {
        let interim = "";
        let finalText = "";
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const res = event.results[i];
          const text = res[0]?.transcript || "";
          if (res.isFinal) {
            finalText += text;
          } else {
            interim += text;
          }
        }
        if (finalText) {
          this.finalTranscript += finalText;
        }
        const preview = (this.finalTranscript + interim).trim();
        els.interimText.textContent = preview || "Listening…";
      };

      this.recognition.onerror = (event) => {
        if (event.error === "not-allowed") {
          showToast("Microphone permission denied. Allow mic access or type below.");
          state.prefs.handsFree = false;
          syncHandsFreeUI();
        } else if (event.error !== "no-speech" && event.error !== "aborted") {
          showToast(`Voice recognition error: ${event.error}`);
        }
      };

      this.recognition.onend = () => {
        state.isListening = false;
        els.micBtn.classList.remove("listening");
        els.heroVoiceOrb.classList.remove("listening");
        els.interimBar.classList.add("hidden");

        const spoken = this.finalTranscript.trim();
        this.finalTranscript = "";
        if (spoken) {
          const promptText =
            state.prefs.micLang === "vi-VN" && state.prefs.mode === "explain"
              ? `What does ${spoken} mean?`
              : spoken;
          sendMessage(promptText);
        }
      };
    }

    start() {
      if (!this.supported) {
        els.chatInput.focus();
        showToast("Speech recognition isn't available in this browser. Type your word below.");
        return;
      }
      if (state.isListening) {
        this.stop();
        return;
      }
      // Pause tutor audio immediately to prevent echo/feedback.
      audioQueue.stop();
      this.recognition.lang = state.prefs.micLang;
      try {
        this.recognition.start();
      } catch {
        // Already started
      }
    }

    stop() {
      if (!this.supported || !state.isListening) return;
      try {
        this.recognition.stop();
      } catch {
        // ignore
      }
    }
  }

  const speechCtrl = new SpeechController();

  // --- Render bilingual text with clickable [[vi:...]] chips ---
  function renderBilingualInto(container, rawText) {
    container.textContent = "";
    const text = rawText || "";
    const re = /\[\[vi:\s*([^\]]*?)\s*\]\]/gi;
    let pos = 0;
    let match;

    while ((match = re.exec(text)) !== null) {
      const before = text.slice(pos, match.index);
      if (before) container.appendChild(document.createTextNode(before));
      const viWord = match[1].trim();
      if (viWord) {
        const chip = el(
          "button",
          {
            type: "button",
            class: "vi-chip",
            title: `Hear “${viWord}” in Vietnamese`,
            onclick: () => audioQueue.speakWord(viWord, state.prefs.speed),
          },
          [el("span", { text: viWord }), el("span", { class: "vi-chip-icon" }, [speakerIcon(12)])]
        );
        container.appendChild(chip);
      }
      pos = re.lastIndex;
    }

    // Handle an unclosed trailing [[vi:... tag gracefully while streaming
    const tail = text.slice(pos);
    const openIdx = tail.search(/\[\[vi:/i);
    if (openIdx !== -1) {
      const plain = tail.slice(0, openIdx);
      if (plain) container.appendChild(document.createTextNode(plain));
      const partial = tail.slice(openIdx).replace(/^\[\[vi:\s*/i, "");
      if (partial) {
        container.appendChild(
          el("span", { class: "vi-chip pending", text: partial })
        );
      }
    } else if (tail) {
      container.appendChild(document.createTextNode(tail));
    }
  }

  function isWordSaved(word) {
    const key = (word || "").trim().toLowerCase().replace(/\s+/g, " ");
    return state.vocab.some(
      (item) => (item.word || "").trim().toLowerCase().replace(/\s+/g, " ") === key
    );
  }

  function renderWordCard(card) {
    const saved = isWordSaved(card.word);
    const saveBtn = el("button", {
      type: "button",
      class: `save-btn${saved ? " saved" : ""}`,
      text: saved ? "Saved" : "Save to Notebook",
      onclick: async () => {
        if (isWordSaved(card.word)) {
          const existing = state.vocab.find(
            (item) =>
              (item.word || "").trim().toLowerCase().replace(/\s+/g, " ") ===
              card.word.trim().toLowerCase().replace(/\s+/g, " ")
          );
          if (existing) {
            await deleteVocabItem(existing.id);
            saveBtn.classList.remove("saved");
            saveBtn.textContent = "Save to Notebook";
          }
          return;
        }
        const created = await saveVocabCard(card);
        if (created) {
          saveBtn.classList.add("saved");
          saveBtn.textContent = "Saved";
        }
      },
    });

    const metaNodes = [];
    if (card.part_of_speech) metaNodes.push(el("span", { text: card.part_of_speech }));
    if (card.ipa_hint) metaNodes.push(el("span", { class: "word-ipa", text: card.ipa_hint }));
    if (card.register) metaNodes.push(el("span", { class: "register-badge", text: card.register }));

    const header = el("div", { class: "word-card-top" }, [
      el("div", { class: "word-heading-group" }, [
        el("h3", { class: "word-headword", text: card.word }),
        metaNodes.length ? el("div", { class: "word-meta-line" }, metaNodes) : null,
      ]),
      el("div", { class: "word-card-actions" }, [
        el(
          "button",
          {
            type: "button",
            class: "audio-btn",
            title: `Pronounce ${card.word} at normal speed`,
            onclick: () => audioQueue.speakWord(card.word, 1.0),
          },
          [speakerIcon(13), "Normal"]
        ),
        el("button", {
          type: "button",
          class: "audio-btn slow",
          title: `Pronounce ${card.word} slowly (0.75×) for tones`,
          text: "0.75× Slow",
          onclick: () => audioQueue.speakWord(card.word, 0.75),
        }),
        saveBtn,
      ]),
    ]);

    const fields = [];
    fields.push(
      el("div", {}, [
        el("span", { class: "card-field-label", text: "Natural meaning" }),
        el("p", { class: "card-field-value meaning", text: card.meaning }),
      ])
    );
    if (card.literal) {
      fields.push(
        el("div", {}, [
          el("span", { class: "card-field-label", text: "Literal roots" }),
          el("p", { class: "card-field-value", text: card.literal }),
        ])
      );
    }
    if (card.syllables) {
      fields.push(
        el("div", {}, [
          el("span", { class: "card-field-label", text: "Syllables & tones" }),
          el("p", { class: "card-field-value", text: card.syllables }),
        ])
      );
    }

    const bodyChildren = [header, el("div", { class: "word-card-grid" }, fields)];

    if (Array.isArray(card.examples) && card.examples.length > 0) {
      const exRows = card.examples.map((ex) =>
        el("div", { class: "example-row" }, [
          el("div", {}, [
            el("p", { class: "example-vi", text: ex.vi || "" }),
            el("p", { class: "example-en", text: ex.en || "" }),
          ]),
          ex.vi
            ? el(
                "button",
                {
                  type: "button",
                  class: "example-play-btn",
                  title: `Hear example: ${ex.vi}`,
                  "aria-label": `Play Vietnamese example: ${ex.vi}`,
                  onclick: () => audioQueue.speakWord(ex.vi, state.prefs.speed),
                },
                [speakerIcon(14)]
              )
            : null,
        ])
      );
      bodyChildren.push(
        el("div", { class: "word-examples" }, [
          el("span", { class: "card-field-label", text: "Examples in context" }),
          ...exRows,
        ])
      );
    }

    if (card.tip) {
      bodyChildren.push(
        el("p", { class: "word-tip" }, [
          el("strong", { text: "Nuance tip: " }),
          card.tip,
        ])
      );
    }

    return el("article", { class: "word-card" }, bodyChildren);
  }

  function showChatStage() {
    els.welcomeView.classList.add("hidden");
    els.chatStream.classList.remove("hidden");
    els.clearChatBtn.classList.remove("hidden");
  }

  function resetSession() {
    audioQueue.stop();
    if (state.activeAbort) {
      state.activeAbort.abort();
      state.activeAbort = null;
    }
    state.history = [];
    state.isStreaming = false;
    els.sendBtn.disabled = false;
    els.chatStream.textContent = "";
    els.chatStream.classList.add("hidden");
    els.welcomeView.classList.remove("hidden");
    els.clearChatBtn.classList.add("hidden");
    els.chatInput.value = "";
    autoResizeTextarea();
  }

  function scrollToBottom() {
    window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" });
  }

  // --- SSE Chat Streaming ---
  async function sendMessage(rawText, modeOverride = null) {
    const message = (rawText || "").trim();
    if (!message || state.isStreaming) return;

    audioQueue.stop();
    showChatStage();
    els.chatInput.value = "";
    autoResizeTextarea();

    const userRow = el("div", { class: "msg-row user" }, [
      el("div", { class: "user-bubble", text: message }),
    ]);
    els.chatStream.appendChild(userRow);

    const proseEl = el("div", { class: "assistant-prose streaming" });
    const thinkingDetails = el("details", { class: "thinking-box hidden" }, [
      el("summary", { text: "Gemma 4 reasoning" }),
      el("pre", { class: "thinking-content" }),
    ]);
    const thinkingContent = thinkingDetails.querySelector(".thinking-content");
    const cardSlot = el("div");
    const actionsSlot = el("div", { class: "msg-actions" });

    const assistantRow = el("div", { class: "msg-row assistant" }, [
      el("div", { class: "assistant-head" }, [
        el("span", { class: "assistant-label" }, [
          el("span", { class: "mini-seal", text: "An", "aria-hidden": "true" }),
          "Cô An",
        ]),
        actionsSlot,
      ]),
      thinkingDetails,
      proseEl,
      cardSlot,
    ]);
    els.chatStream.appendChild(assistantRow);
    scrollToBottom();

    state.isStreaming = true;
    els.sendBtn.disabled = true;

    const controller = new AbortController();
    state.activeAbort = controller;

    let fullText = "";
    let thinkingText = "";
    let renderedCard = null;
    const modeToUse = modeOverride || state.prefs.mode;
    const priorHistory = state.history.slice(-16);

    const replayBtn = el(
      "button",
      {
        type: "button",
        class: "msg-action-btn hidden",
        title: "Replay this explanation aloud",
        onclick: () => {
          audioQueue.stop();
          audioQueue.enqueueBilingual(fullText, state.prefs.speed, false);
        },
      },
      [speakerIcon(12), "Replay"]
    );
    actionsSlot.appendChild(replayBtn);

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          message,
          history: priorHistory,
          model: state.prefs.model,
          dialect: state.prefs.dialect,
          mode: modeToUse,
          think: state.prefs.think,
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`Tutor server returned HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let sentenceCount = 0;

      const handleEvent = (eventName, data) => {
        if (eventName === "thinking") {
          thinkingText += data.text || "";
          thinkingDetails.classList.remove("hidden");
          thinkingContent.textContent = thinkingText;
        } else if (eventName === "token") {
          fullText += data.text || "";
          renderBilingualInto(proseEl, fullText);
          scrollToBottom();
        } else if (eventName === "sentence") {
          sentenceCount += 1;
          if (state.prefs.autoSpeak && data.text) {
            audioQueue.enqueueBilingual(data.text, state.prefs.speed, false);
          }
        } else if (eventName === "card") {
          renderedCard = data;
          cardSlot.textContent = "";
          cardSlot.appendChild(renderWordCard(data));
          scrollToBottom();
        } else if (eventName === "error") {
          proseEl.classList.remove("streaming");
          assistantRow.appendChild(
            el("div", { class: "msg-error", text: data.message || "Tutor error." })
          );
          if (data.kind === "ollama") refreshHealth();
        } else if (eventName === "done") {
          if (state.prefs.autoSpeak && state.prefs.handsFree && sentenceCount > 0) {
            if (audioQueue.playing || audioQueue.queue.length > 0) {
              state.handsFreePending = true;
            }
          }
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sepIdx;
        while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
          const frame = buffer.slice(0, sepIdx);
          buffer = buffer.slice(sepIdx + 2);
          if (!frame.trim()) continue;

          let eventName = "message";
          const dataLines = [];
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).trim());
            }
          }
          if (dataLines.length > 0) {
            try {
              handleEvent(eventName, JSON.parse(dataLines.join("\n")));
            } catch {
              // ignore malformed frame
            }
          }
        }
      }

      if (fullText.trim()) {
        renderBilingualInto(proseEl, fullText);
        replayBtn.classList.remove("hidden");
        state.history.push({ role: "user", content: message });
        state.history.push({ role: "assistant", content: fullText });
      } else if (!renderedCard && !assistantRow.querySelector(".msg-error")) {
        proseEl.textContent = "I didn't receive a reply. Check that Ollama and the selected Gemma 4 model are ready.";
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        assistantRow.appendChild(
          el("div", {
            class: "msg-error",
            text: `Connection error: ${err.message || "Could not reach tutor backend."}`,
          })
        );
      }
    } finally {
      proseEl.classList.remove("streaming");
      state.isStreaming = false;
      state.activeAbort = null;
      els.sendBtn.disabled = false;
      if (
        state.prefs.handsFree &&
        state.handsFreePending &&
        !audioQueue.playing &&
        audioQueue.queue.length === 0
      ) {
        state.handsFreePending = false;
        setTimeout(() => speechCtrl.start(), 350);
      }
    }
  }

  // --- Health, Ollama Models & Voice Setup ---
  function populateVoiceSelect(selectEl, list, selectedId) {
    selectEl.textContent = "";
    for (const v of list) {
      const opt = el("option", { value: v.id, text: v.label });
      if (v.id === selectedId) opt.selected = true;
      selectEl.appendChild(opt);
    }
  }

  function updateOllamaUI(info) {
    state.ollama = info;
    const chip = els.ollamaStatusBtn;
    chip.classList.remove("status-checking", "status-online", "status-warn", "status-offline");

    els.modelSelect.textContent = "";
    const models = info.models || [];

    if (models.length > 0) {
      for (const m of models) {
        const label = m.parameter_size ? `${m.name} (${m.parameter_size})` : m.name;
        const opt = el("option", { value: m.name, text: label });
        els.modelSelect.appendChild(opt);
      }
      const names = models.map((m) => m.name);
      if (!names.includes(state.prefs.model)) {
        state.prefs.model = info.has_default_model ? info.default_model : names[0];
        savePrefs(state.prefs);
      }
      els.modelSelect.value = state.prefs.model;
    } else {
      els.modelSelect.appendChild(
        el("option", { value: state.prefs.model, text: `${state.prefs.model} (not pulled yet)` })
      );
    }

    els.heroModelName.textContent = state.prefs.model;

    if (!info.connected) {
      chip.classList.add("status-offline");
      els.ollamaStatusLabel.textContent = "Ollama offline";
      els.ollamaBanner.classList.remove("hidden");
      els.ollamaBannerTitle.textContent = "Ollama is offline.";
      els.ollamaBannerDesc.textContent =
        "Start Ollama on your machine and pull Gemma 4 to begin voiced explanations.";
      els.ollamaBannerCmd.textContent = "ollama serve";
      els.modalOllamaSummary.textContent =
        info.error || "Could not reach Ollama at http://localhost:11434.";
    } else if (!models.length || (!info.has_default_model && !models.some((m) => m.name === state.prefs.model))) {
      chip.classList.add("status-warn");
      els.ollamaStatusLabel.textContent = "Model needed";
      els.ollamaBanner.classList.remove("hidden");
      els.ollamaBannerTitle.textContent = `${info.default_model} isn't pulled yet.`;
      els.ollamaBannerDesc.textContent = "Pull Gemma 4 in Ollama or pick another installed model in Settings.";
      els.ollamaBannerCmd.textContent = `ollama pull ${info.default_model}`;
      els.modalOllamaSummary.textContent = `Connected to Ollama (${models.length} models found). Pull ${info.default_model} for the recommended experience.`;
    } else {
      chip.classList.add("status-online");
      els.ollamaStatusLabel.textContent = `${state.prefs.model}`;
      els.ollamaBanner.classList.add("hidden");
      els.modalOllamaSummary.textContent = `Connected to Ollama at ${info.base_url} · ${models.length} model${models.length === 1 ? "" : "s"} available.`;
    }
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.voices) {
        state.voices = data.voices;
        populateVoiceSelect(els.enVoiceSelect, state.voices.en, state.prefs.enVoice);
        populateVoiceSelect(els.viVoiceSelect, state.voices.vi, state.prefs.viVoice);
      }
      if (data.ollama) updateOllamaUI(data.ollama);
    } catch {
      updateOllamaUI({
        connected: false,
        base_url: "http://localhost:11434",
        models: [],
        default_model: state.prefs.model,
        has_default_model: false,
        error: "Could not reach the local FastAPI backend.",
      });
    }
  }

  // --- Vocabulary Notebook ---
  async function loadVocab() {
    try {
      const res = await fetch("/api/vocab");
      if (!res.ok) return;
      const data = await res.json();
      state.vocab = data.items || [];
      renderVocabList();
    } catch {
      // ignore
    }
  }

  async function saveVocabCard(card) {
    try {
      const res = await fetch("/api/vocab", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(card),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const saved = await res.json();
      state.vocab = [saved, ...state.vocab.filter((x) => x.id !== saved.id)];
      renderVocabList();
      showToast(`Saved “${saved.word}” to your Notebook`);
      return saved;
    } catch {
      showToast("Could not save word right now.");
      return null;
    }
  }

  async function deleteVocabItem(id) {
    try {
      const res = await fetch(`/api/vocab/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!res.ok) return;
      state.vocab = state.vocab.filter((x) => x.id !== id);
      renderVocabList();
    } catch {
      showToast("Could not remove item.");
    }
  }

  function renderVocabList() {
    els.notebookCount.textContent = String(state.vocab.length);
    const query = (els.vocabSearch.value || "").trim().toLowerCase();
    const items = query
      ? state.vocab.filter(
          (item) =>
            (item.word || "").toLowerCase().includes(query) ||
            (item.meaning || "").toLowerCase().includes(query) ||
            (item.literal || "").toLowerCase().includes(query)
        )
      : state.vocab;

    els.vocabList.textContent = "";
    if (items.length === 0) {
      els.vocabList.appendChild(
        el("p", {
          class: "vocab-empty",
          text: query
            ? "No saved words match your search."
            : "Your notebook is empty. Ask Cô An about a Vietnamese word and click Save to build your study deck.",
        })
      );
      return;
    }

    for (const item of items) {
      const card = el("div", { class: "vocab-item" }, [
        el("div", { class: "vocab-item-top" }, [
          el("div", {}, [
            el("h3", { class: "vocab-item-word", text: item.word }),
            el("p", { class: "vocab-item-meaning", text: item.meaning }),
            item.syllables
              ? el("p", { class: "vocab-item-meta", text: item.syllables })
              : null,
          ]),
          item.register
            ? el("span", { class: "register-badge", text: item.register })
            : null,
        ]),
        el("div", { class: "vocab-item-actions" }, [
          el(
            "button",
            {
              type: "button",
              class: "audio-btn",
              onclick: () => audioQueue.speakWord(item.word, 1.0),
            },
            [speakerIcon(13), "Play"]
          ),
          el("button", {
            type: "button",
            class: "audio-btn slow",
            text: "0.75×",
            onclick: () => audioQueue.speakWord(item.word, 0.75),
          }),
          el("button", {
            type: "button",
            class: "msg-action-btn",
            text: "Ask again",
            onclick: () => {
              closeNotebook();
              sendMessage(`What does ${item.word} mean?`);
            },
          }),
          el("button", {
            type: "button",
            class: "delete-btn",
            text: "Remove",
            onclick: () => deleteVocabItem(item.id),
          }),
        ]),
      ]);
      els.vocabList.appendChild(card);
    }
  }

  function openNotebook() {
    els.notebookBackdrop.classList.remove("hidden");
    els.notebookDrawer.classList.add("open");
    els.notebookDrawer.setAttribute("aria-hidden", "false");
    els.openNotebookBtn.setAttribute("aria-expanded", "true");
    els.vocabSearch.focus();
  }

  function closeNotebook() {
    els.notebookBackdrop.classList.add("hidden");
    els.notebookDrawer.classList.remove("open");
    els.notebookDrawer.setAttribute("aria-hidden", "true");
    els.openNotebookBtn.setAttribute("aria-expanded", "false");
  }

  function openSettings() {
    els.settingsModal.classList.remove("hidden");
    refreshHealth();
  }

  function closeSettings() {
    els.settingsModal.classList.add("hidden");
  }

  // --- Sync UI controls with saved prefs ---
  function syncDialectUI() {
    document.querySelectorAll("[data-dialect]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-dialect") === state.prefs.dialect);
    });
  }

  function syncModeUI() {
    document.querySelectorAll("[data-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-mode") === state.prefs.mode);
    });
  }

  function syncHandsFreeUI() {
    els.handsfreeBtn.setAttribute("aria-pressed", String(state.prefs.handsFree));
    els.handsfreeBtn.classList.toggle("active", state.prefs.handsFree);
  }

  function syncMicLangUI() {
    els.micLangLabel.textContent = state.prefs.micLang === "vi-VN" ? "VI" : "EN";
    els.micLangBtn.classList.toggle("active", state.prefs.micLang === "vi-VN");
  }

  function autoResizeTextarea() {
    els.chatInput.style.height = "auto";
    els.chatInput.style.height = `${Math.min(els.chatInput.scrollHeight, 112)}px`;
  }

  // --- Event Listeners ---
  function bindEvents() {
    els.brandHomeBtn.addEventListener("click", resetSession);
    els.clearChatBtn.addEventListener("click", resetSession);

    document.querySelectorAll("[data-dialect]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.prefs.dialect = btn.getAttribute("data-dialect");
        savePrefs(state.prefs);
        syncDialectUI();
      });
    });

    document.querySelectorAll("[data-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.prefs.mode = btn.getAttribute("data-mode");
        savePrefs(state.prefs);
        syncModeUI();
      });
    });

    els.starterChips.addEventListener("click", (ev) => {
      const chip = ev.target.closest(".starter-chip");
      if (!chip) return;
      sendMessage(chip.getAttribute("data-query"));
    });

    els.chatForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      sendMessage(els.chatInput.value);
    });

    els.chatInput.addEventListener("input", autoResizeTextarea);
    els.chatInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        sendMessage(els.chatInput.value);
      }
    });

    els.heroVoiceOrb.addEventListener("click", () => speechCtrl.start());
    els.micBtn.addEventListener("click", () => speechCtrl.start());
    els.stopAudioBtn.addEventListener("click", () => audioQueue.stop());

    els.micLangBtn.addEventListener("click", () => {
      state.prefs.micLang = state.prefs.micLang === "en-US" ? "vi-VN" : "en-US";
      savePrefs(state.prefs);
      syncMicLangUI();
      showToast(
        state.prefs.micLang === "vi-VN"
          ? "Mic listening in Vietnamese (vi-VN)"
          : "Mic listening in English (en-US)"
      );
    });

    els.handsfreeBtn.addEventListener("click", () => {
      state.prefs.handsFree = !state.prefs.handsFree;
      savePrefs(state.prefs);
      syncHandsFreeUI();
      showToast(state.prefs.handsFree ? "Hands-free conversation loop ON" : "Hands-free OFF");
    });

    // Notebook drawer
    els.openNotebookBtn.addEventListener("click", openNotebook);
    els.closeNotebookBtn.addEventListener("click", closeNotebook);
    els.notebookBackdrop.addEventListener("click", closeNotebook);
    els.vocabSearch.addEventListener("input", renderVocabList);
    els.startQuizBtn.addEventListener("click", () => {
      closeNotebook();
      const quizPrompt =
        state.vocab.length > 0
          ? "Let's start a voice flashcard quiz using my saved Vietnamese words! Quiz me on the first word."
          : "Let's do a quick beginner Vietnamese-to-English voice flashcard quiz! Give me one common word to guess.";
      sendMessage(quizPrompt, "quiz");
    });

    // Settings modal & Ollama banner
    els.openSettingsBtn.addEventListener("click", openSettings);
    els.ollamaStatusBtn.addEventListener("click", openSettings);
    els.bannerSetupBtn.addEventListener("click", openSettings);
    els.bannerRetryBtn.addEventListener("click", refreshHealth);
    els.closeSettingsBtn.addEventListener("click", closeSettings);
    els.settingsModal.addEventListener("click", (ev) => {
      if (ev.target === els.settingsModal) closeSettings();
    });
    els.refreshModelsBtn.addEventListener("click", refreshHealth);

    els.modelSelect.addEventListener("change", () => {
      state.prefs.model = els.modelSelect.value;
      savePrefs(state.prefs);
      els.heroModelName.textContent = state.prefs.model;
      if (state.ollama.connected) {
        els.ollamaStatusLabel.textContent = state.prefs.model;
      }
    });

    els.enVoiceSelect.addEventListener("change", () => {
      state.prefs.enVoice = els.enVoiceSelect.value;
      savePrefs(state.prefs);
    });

    els.viVoiceSelect.addEventListener("change", () => {
      state.prefs.viVoice = els.viVoiceSelect.value;
      savePrefs(state.prefs);
    });

    els.speedRange.addEventListener("input", () => {
      const val = Number(els.speedRange.value);
      state.prefs.speed = val;
      els.speedValue.textContent = `${val.toFixed(2)}×`;
      savePrefs(state.prefs);
    });

    els.autoSpeakToggle.addEventListener("change", () => {
      state.prefs.autoSpeak = els.autoSpeakToggle.checked;
      savePrefs(state.prefs);
    });

    els.deepThinkToggle.addEventListener("change", () => {
      state.prefs.think = els.deepThinkToggle.checked;
      savePrefs(state.prefs);
    });

    document.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = document.getElementById(btn.getAttribute("data-copy-target"));
        if (!target) return;
        navigator.clipboard?.writeText(target.textContent || "").then(() => {
          showToast(`Copied: ${target.textContent}`);
        });
      });
    });

    // Global keyboard shortcuts: Hold Space to talk (when not typing), Esc to interrupt/close
    window.addEventListener("keydown", (ev) => {
      const tag = document.activeElement?.tagName;
      const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

      if (ev.key === "Escape") {
        audioQueue.stop();
        speechCtrl.stop();
        closeNotebook();
        closeSettings();
        return;
      }

      if (ev.code === "Space" && !typing && !ev.repeat && !state.spaceHeld) {
        if (!els.settingsModal.classList.contains("hidden")) return;
        ev.preventDefault();
        state.spaceHeld = true;
        if (!state.isListening) speechCtrl.start();
      }
    });

    window.addEventListener("keyup", (ev) => {
      if (ev.code === "Space" && state.spaceHeld) {
        state.spaceHeld = false;
        if (state.isListening) speechCtrl.stop();
      }
    });
  }

  // --- Bootstrap ---
  function init() {
    syncDialectUI();
    syncModeUI();
    syncHandsFreeUI();
    syncMicLangUI();
    populateVoiceSelect(els.enVoiceSelect, state.voices.en, state.prefs.enVoice);
    populateVoiceSelect(els.viVoiceSelect, state.voices.vi, state.prefs.viVoice);
    els.speedRange.value = String(state.prefs.speed);
    els.speedValue.textContent = `${Number(state.prefs.speed).toFixed(2)}×`;
    els.autoSpeakToggle.checked = Boolean(state.prefs.autoSpeak);
    els.deepThinkToggle.checked = Boolean(state.prefs.think);
    els.heroModelName.textContent = state.prefs.model;

    bindEvents();
    refreshHealth();
    loadVocab();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
