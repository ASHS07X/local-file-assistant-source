import { speechKindForText, routeSpeechSegments, speechChunksForText } from "/static/speech.mjs?v=17";
import { ChatLoadGate, openChatSafely, ollamaStatusFor } from "/static/ui_state.mjs?v=16";
import { filterAttachmentFiles } from "/static/attachments.mjs?v=2";

const messageInput = document.getElementById("message");
const sendBtn = document.getElementById("sendBtn");
const messages = document.getElementById("messages");
const modelSelect = document.getElementById("modelSelect");
const systemStatus = document.getElementById("systemStatus");
const sidebarStatus = document.querySelector(".sidebar-status");
const chatLoadStatus = document.getElementById("chatLoadStatus");
const fileInput = document.getElementById("fileInput");
const attachmentPreview = document.getElementById("attachmentPreview");
const attachmentStatus = document.getElementById("attachmentStatus");
const mainSurface = document.querySelector(".main");
const dropOverlay = document.getElementById("dropOverlay");
const voiceButton = document.getElementById("voiceBtn");
const voiceModeButton = document.getElementById("voiceModeBtn");
const voiceStatus = document.getElementById("voiceStatus");
const englishVoiceSelect = document.getElementById("englishVoiceSelect");
const tamilVoiceSelect = document.getElementById("tamilVoiceSelect");
const tamilModelSelect = document.getElementById("tamilModelSelect");
const previewEnglishVoiceBtn = document.getElementById("previewEnglishVoiceBtn");
const previewTamilVoiceBtn = document.getElementById("previewTamilVoiceBtn");
const voicePreferencesPanel = document.querySelector(".voice-preferences");
const speechRateInput = document.getElementById("speechRateInput");
const speechRateValue = document.getElementById("speechRateValue");
const voicePreferencesStatus = document.getElementById("voicePreferencesStatus");
let voicePreferences = { english_voice: "bm_fable", tamil_voice: "male", tamil_model_size: "1.4m", speech_rate: 1 };
let ttsStatus = { english_ready: false, english_voices: [], tamil_ready: false, tamil_voices: [], tamil_model_sizes: [] };
const MAX_ATTACHMENTS = 5;
const LARGE_FILE_CONFIRMATION_SECONDS = 30;
const MAX_VOICE_DURATION_MS = 60_000;
const MAX_VOICE_BYTES = 12 * 1024 * 1024;
let currentChatId = null;
const chatLoadGate = new ChatLoadGate();
let allChats = [];
let activeRequest = null;
let processingController = null;
let processingRequestId = "";
let processingChatId = null;
let isPreparingMessage = false;
let pendingFiles = [];
let attachmentSelectionError = "";
let ocrStatusLabel = "";
let appSettings = { selected_model: "", memory_enabled: true };
const pendingSensitiveMemories = new Map();
let profileImportDraft = null;
let profileImportController = null;
let voiceRecorder = null;
let voiceStream = null;
let voiceChunks = [];
let voiceStopTimer = null;
let voiceBusy = false;
let voiceReady = false;
let voiceSessionChatId = null;
let activeSpeechPlayback = null;
let voiceModeEnabled = false;
function stopSpeechPlayback() {
    const playback = activeSpeechPlayback;
    activeSpeechPlayback = null;
    playback?.cancelCurrent?.();
    if (!playback) return;
    playback.controller?.abort();
    if (playback.audio) {
        playback.audio.pause();
        playback.audio.src = "";
    }
    if (playback.objectUrl) URL.revokeObjectURL(playback.objectUrl);
    playback.button.textContent = playback.idleText;
    playback.button.setAttribute("aria-label", playback.idleAria);
    if (playback.automatic && voiceModeEnabled) setVoiceStatus("Reply playback stopped.");
}

function showSpeechFeedback(actions, message) {
    let feedback = actions.querySelector(".speech-feedback");
    if (!feedback) {
        feedback = document.createElement("span");
        feedback.className = "speech-feedback";
        feedback.setAttribute("role", "status");
        actions.appendChild(feedback);
    }
    feedback.textContent = message;
    clearTimeout(feedback._clearTimer);
    feedback._clearTimer = setTimeout(() => feedback.remove(), 5000);
}

function finishSpeechPlayback(playback) {
    if (activeSpeechPlayback !== playback) return;
    stopSpeechPlayback();
    if (playback.automatic && voiceModeEnabled) setVoiceStatus("Reply finished speaking.");
}

async function playLocalSpeechAudio(playback, endpoint, payload, fallbackMessage, playbackRate = 1) {
    playback.controller = new AbortController();
    const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: playback.controller.signal,
    });
    if (!response.ok) {
        let detail = fallbackMessage;
        try { detail = (await response.json()).detail || detail; } catch { /* Keep the local fallback. */ }
        throw new Error(detail);
    }
    if (activeSpeechPlayback !== playback) return;
    const audioBlob = await response.blob();
    if (activeSpeechPlayback !== playback) return;
    if (playback.objectUrl) URL.revokeObjectURL(playback.objectUrl);
    playback.objectUrl = URL.createObjectURL(audioBlob);
    playback.audio = new Audio(playback.objectUrl);
    playback.audio.playbackRate = playbackRate;
    await new Promise((resolve, reject) => {
        let settled = false;
        const finish = () => {
            if (settled) return;
            settled = true;
            playback.cancelCurrent = null;
            resolve();
        };
        const fail = () => {
            if (settled) return;
            settled = true;
            playback.cancelCurrent = null;
            reject(new Error("The local Tamil voice could not play this section."));
        };
        playback.cancelCurrent = finish;
        playback.audio.addEventListener("ended", finish, { once: true });
        playback.audio.addEventListener("error", fail, { once: true });
        playback.audio.play().catch(fail);
    });
}

function playEnglishSegment(playback, text, voice, speed) {
    return playLocalSpeechAudio(
        playback,
        "/tts/english",
        { text, voice: voice || "bm_fable", speed },
        "The local English voice could not read this section.",
    );
}

function playTamilSegment(playback, text, voice, rate, modelSize) {
    return playLocalSpeechAudio(
        playback,
        "/tts/tamil",
        { text, voice, model_size: modelSize },
        "The local Tamil voice could not read this section.",
        rate,
    );
}

async function speakReply(text, kind, button, actions, automatic = false) {
    if (activeSpeechPlayback?.button === button) {
        stopSpeechPlayback();
        return;
    }
    stopSpeechPlayback();

    const playback = {
        button,
        controller: null,
        audio: null,
        objectUrl: null,
        cancelCurrent: null,
        automatic,
        idleText: button.dataset.idleText || "Speak",
        idleAria: button.dataset.idleAria || "Read this reply aloud",
    };
    activeSpeechPlayback = playback;
    button.textContent = "Stop";
    button.setAttribute("aria-label", "Stop reading this reply");
    if (automatic) setVoiceStatus("Preparing local speech playback…");

    try {
        const plan = routeSpeechSegments(text, voicePreferences);
        if (kind === "tanglish" || plan.kind === "tanglish") {
            showSpeechFeedback(actions, "Tanglish replies stay on screen.");
            stopSpeechPlayback();
            return;
        }
        if (!plan.segments.length) throw new Error("This reply has no supported offline voice.");

        for (const segment of plan.segments) {
            if (activeSpeechPlayback !== playback) return;
            if (automatic) setVoiceStatus(`Speaking ${segment.kind === "tamil" ? "Tamil" : "English"} locally…`);
            if (segment.kind === "english") {
                const chunks = speechChunksForText(segment.text);
                if (!chunks.length) continue;
                for (const chunk of chunks) {
                    if (activeSpeechPlayback !== playback) return;
                    await playEnglishSegment(playback, chunk, segment.voice, segment.rate);
                }
            } else {
                const chunks = speechChunksForText(segment.text, 420, "tamil");
                for (const chunk of chunks) {
                    if (activeSpeechPlayback !== playback) return;
                    await playTamilSegment(
                        playback,
                        chunk,
                        segment.voice,
                        segment.rate,
                        segment.model_size,
                    );
                }
            }
        }
        finishSpeechPlayback(playback);
    } catch (error) {
        if (error.name === "AbortError" || activeSpeechPlayback !== playback) return;
        showSpeechFeedback(actions, error.message || "Speech playback failed.");
        stopSpeechPlayback();
        if (automatic) setVoiceStatus(error.message || "Speech playback failed.", "error");
    }
}

function savedModel() {
    try {
        return localStorage.getItem("local_assistant-model");
    } catch {
        return null;
    }
}

function rememberModel(model) {
    try {
        localStorage.setItem("local_assistant-model", model);
    } catch {
        // The selector still works for this session if browser storage is disabled.
    }
}

function setOllamaStatus(state, text) {
    const status = ollamaStatusFor(state, state === "online" ? 1 : 0);
    systemStatus.dataset.state = status.state;
    systemStatus.textContent = `● ${status.topbar || text}`;
    sidebarStatus.dataset.state = status.state;
    sidebarStatus.setAttribute("aria-label", status.label);
}

function setVoiceStatus(text, state = "info") {
    voiceStatus.textContent = text;
    voiceStatus.hidden = !text;
    if (text) voiceStatus.dataset.state = state;
    else delete voiceStatus.dataset.state;
}

function setVoiceMode(enabled, announce = true) {
    const stoppingAutomaticPlayback = !enabled && activeSpeechPlayback?.automatic;
    voiceModeEnabled = Boolean(enabled);
    if (stoppingAutomaticPlayback) stopSpeechPlayback();
    voiceModeButton.setAttribute("aria-pressed", String(voiceModeEnabled));
    voiceModeButton.textContent = voiceModeEnabled ? "Voice Mode On" : "Voice Mode Off";
    voiceModeButton.classList.toggle("active", voiceModeEnabled);
    voiceModeButton.title = voiceModeEnabled
        ? "Voice Mode is on. Tap Speak, review the transcript, then Send; eligible replies play aloud. The mic never listens in the background."
        : "Turn on automatic local spoken replies. Microphone recording remains push-to-talk.";
    try {
        localStorage.setItem("local_assistant-voice-mode", voiceModeEnabled ? "1" : "0");
    } catch {
        // Voice Mode still works for this session if browser storage is unavailable.
    }

    if (!announce) return;
    if (voiceModeEnabled) {
        setVoiceStatus("Voice Mode is on. Tap Speak, review the transcript, then Send; eligible replies will play aloud.");
    } else if (stoppingAutomaticPlayback) {
        setVoiceStatus("Voice Mode is off.");
    } else if (voiceStatus.textContent.startsWith("Voice Mode is on.")) {
        setVoiceStatus("");
    }
}

function restoreVoiceMode() {
    try {
        voiceModeEnabled = localStorage.getItem("local_assistant-voice-mode") === "1";
    } catch {
        voiceModeEnabled = false;
    }
    setVoiceMode(voiceModeEnabled, false);
    if (voiceModeEnabled) {
        setVoiceStatus("Voice Mode is on. Tap Speak, review the transcript, then Send; eligible replies will play aloud.");
    }
}

async function loadSpeechStatus() {
    voiceButton.disabled = true;
    try {
        const response = await fetch("/speech/status", { cache: "no-store" });
        if (!response.ok) throw new Error("Offline speech status is unavailable.");
        const status = await response.json();
        voiceReady = Boolean(status.ready);
        voiceButton.disabled = !voiceReady;
        if (voiceReady) {
            voiceButton.title = "Speak a message; review the local transcription before sending";
            if (voiceModeEnabled) {
                setVoiceStatus("Voice Mode is on. Tap Speak, review the transcript, then Send; eligible replies will play aloud.");
            } else if (voiceStatus.textContent.startsWith("Offline speech model")) {
                setVoiceStatus("");
            }
        } else {
            voiceButton.title = status.setup || "Set up the local speech model first.";
            setVoiceStatus("Offline speech model is missing. Run setup_speech_model.bat once while online.", "error");
        }
    } catch {
        voiceReady = false;
        voiceButton.disabled = true;
        setVoiceStatus("Unable to check local speech setup. Restart Local File Assistant and try again.", "error");
    }
}

function releaseVoiceStream() {
    if (voiceStopTimer) clearTimeout(voiceStopTimer);
    voiceStopTimer = null;
    if (voiceStream) voiceStream.getTracks().forEach((track) => track.stop());
    voiceStream = null;
}

async function transcribeVoiceBlob(blob, sessionChatId) {
    voiceBusy = true;
    voiceButton.disabled = true;
    voiceButton.textContent = "Transcribing…";
    sendBtn.disabled = true;
    setVoiceStatus("Transcribing locally… your audio stays on this device.");
    try {
        if (!blob.size) throw new Error("The recording was empty. Try again.");
        if (blob.size > MAX_VOICE_BYTES) throw new Error("That recording is too large. Keep it under 12 MB.");

        const formData = new FormData();
        const extension = blob.type.includes("mp4") ? "mp4" : (blob.type.includes("ogg") ? "ogg" : "webm");
        formData.append("audio", blob, `speech.${extension}`);
        const response = await fetch("/speech/transcribe", { method: "POST", body: formData });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || "Local transcription failed. Try again.");
        const transcript = String(result.text || "").trim();
        if (!transcript) {
            setVoiceStatus("No speech was detected. Try speaking a little closer to the microphone.", "error");
            return;
        }
        if (String(currentChatId) !== String(sessionChatId)) {
            setVoiceStatus("The chat changed while transcribing, so the text was not placed in another chat.", "error");
            return;
        }

        const existingText = messageInput.value;
        messageInput.value = existingText
            ? `${existingText}${existingText.endsWith("\n") ? "" : "\n"}${transcript}`
            : transcript;
        messageInput.focus();
        const language = { en: "English", ta: "Tamil" }[result.language] || "speech";
        setVoiceStatus(`${language} transcription added. Review it, then press Send.`);
    } catch (error) {
        setVoiceStatus(error.message || "Local transcription failed. Try again.", "error");
        if ((error.message || "").toLowerCase().includes("model")) loadSpeechStatus();
    } finally {
        voiceBusy = false;
        voiceButton.classList.remove("recording");
        voiceButton.textContent = "🎙 Speak";
        voiceButton.setAttribute("aria-label", "Start voice input");
        voiceButton.setAttribute("aria-pressed", "false");
        voiceButton.disabled = !voiceReady;
        if (!activeRequest && !isPreparingMessage) sendBtn.disabled = false;
    }
}

async function startVoiceRecording() {
    if (voiceBusy || activeRequest || isPreparingMessage) {
        setVoiceStatus("Finish the current action before recording.", "error");
        return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
        setVoiceStatus("Microphone recording is not supported by this browser.", "error");
        return;
    }

    try {
        voiceStream = await navigator.mediaDevices.getUserMedia({
            audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        });
        if (activeRequest || isPreparingMessage) {
            releaseVoiceStream();
            setVoiceStatus("Finish the current action before recording.", "error");
            return;
        }
        voiceChunks = [];
        voiceSessionChatId = currentChatId;
        const options = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
            ? { mimeType: "audio/webm;codecs=opus" }
            : undefined;
        voiceRecorder = options ? new MediaRecorder(voiceStream, options) : new MediaRecorder(voiceStream);
        voiceRecorder.addEventListener("dataavailable", (event) => {
            if (event.data?.size) voiceChunks.push(event.data);
        });
        voiceRecorder.addEventListener("stop", () => {
            const blob = new Blob(voiceChunks, { type: voiceRecorder?.mimeType || voiceChunks[0]?.type || "audio/webm" });
            voiceRecorder = null;
            releaseVoiceStream();
            void transcribeVoiceBlob(blob, voiceSessionChatId);
        }, { once: true });
        voiceRecorder.start(250);
        voiceButton.textContent = "Stop";
        voiceButton.classList.add("recording");
        voiceButton.setAttribute("aria-label", "Stop recording");
        voiceButton.setAttribute("aria-pressed", "true");
        sendBtn.disabled = true;
        setVoiceStatus("Recording… press Stop when you’re done. Maximum 60 seconds.");
        voiceStopTimer = setTimeout(() => {
            if (voiceRecorder?.state === "recording") voiceRecorder.stop();
        }, MAX_VOICE_DURATION_MS);
    } catch (error) {
        releaseVoiceStream();
        voiceRecorder = null;
        voiceButton.classList.remove("recording");
        voiceButton.textContent = "🎙 Speak";
        voiceButton.setAttribute("aria-label", "Start voice input");
        voiceButton.setAttribute("aria-pressed", "false");
        setVoiceStatus(error.name === "NotAllowedError"
            ? "Microphone permission was denied. Allow microphone access for this local app to use voice input."
            : "Unable to start the microphone. Check that it is connected and try again.", "error");
    }
}

voiceButton.addEventListener("click", () => {
    if (voiceRecorder?.state === "recording") {
        voiceRecorder.stop();
        return;
    }
    void startVoiceRecording();
});

voiceModeButton.addEventListener("click", () => setVoiceMode(!voiceModeEnabled));

async function loadModelInfo() {
    const currentSelection = modelSelect.value;
    const previousSelection = currentSelection && !currentSelection.startsWith("Loading")
        ? currentSelection
        : savedModel();
    try {
        const [response, settingsResponse] = await Promise.all([
            fetch("/models", { cache: "no-store" }),
            fetch("/settings", { cache: "no-store" }),
        ]);
        if (!response.ok) throw new Error("Unable to read local Ollama models");
        const data = await response.json();
        if (settingsResponse.ok) appSettings = await settingsResponse.json();
        modelSelect.replaceChildren();

        if (!data.models.length) {
            const option = document.createElement("option");
            option.value = "";
            option.textContent = data.status === "offline"
                ? "Ollama unavailable"
                : "No local models installed";
            modelSelect.appendChild(option);
            modelSelect.disabled = true;
            setOllamaStatus(
                data.status === "offline" ? "offline" : "empty",
                data.status === "offline" ? "OLLAMA OFFLINE" : "NO LOCAL MODEL"
            );
            return;
        }

        data.models.forEach((model) => {
            const option = document.createElement("option");
            option.value = model;
            option.textContent = model;
            modelSelect.appendChild(option);
        });

        const storedSelection = appSettings.selected_model || previousSelection;
        const selected = data.models.includes(storedSelection)
            ? storedSelection
            : (data.default || data.models[0]);
        modelSelect.value = selected;
        modelSelect.disabled = Boolean(activeRequest);
        rememberModel(selected);
        if (appSettings.selected_model !== selected) {
            updateLocalSettings({ selected_model: selected }).catch((error) =>
                console.error("Unable to save local model preference", error)
            );
        }
        setOllamaStatus("online", "LOCAL MODEL ONLINE");
    } catch (error) {
        modelSelect.replaceChildren();
        const option = document.createElement("option");
        option.value = "";
        option.textContent = "Ollama unavailable";
        modelSelect.appendChild(option);
        modelSelect.disabled = true;
        setOllamaStatus("offline", "OLLAMA OFFLINE");
        console.error(error);
    }
}

async function updateLocalSettings(changes) {
    const response = await fetch("/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(changes),
    });
    if (!response.ok) throw new Error("Unable to save local settings.");
    appSettings = await response.json();
    return appSettings;
}

modelSelect.addEventListener("change", () => {
    rememberModel(modelSelect.value);
    updateLocalSettings({ selected_model: modelSelect.value }).catch((error) =>
        console.error("Unable to save local model preference", error)
    );
});

function renderSpeechRateValue() {
    const rate = Number(speechRateInput.value) || 1;
    speechRateValue.textContent = `${rate.toFixed(2).replace(/0$/, "")}×`;
}

function renderEnglishVoiceOptions(voices = ttsStatus.english_voices) {
    englishVoiceSelect.replaceChildren();

    voices.forEach((voice) => {
        const option = document.createElement("option");
        option.value = voice.id;
        option.textContent = voice.name;
        englishVoiceSelect.appendChild(option);
    });
    englishVoiceSelect.disabled = voices.length === 0;
    englishVoiceSelect.value = voices.some((voice) => voice.id === voicePreferences.english_voice)
        ? voicePreferences.english_voice
        : (voices.some((voice) => voice.id === "bm_fable") ? "bm_fable" : voices[0]?.id || "");
    voicePreferences.english_voice = englishVoiceSelect.value;
    previewEnglishVoiceBtn.disabled = voices.length === 0 || !ttsStatus.english_ready;
}

function renderTamilVoiceOptions(voices) {
    tamilVoiceSelect.replaceChildren();
    if (!voices.length) {
        const option = document.createElement("option");
        option.value = "";
        option.textContent = "Kuyil voice not installed";
        tamilVoiceSelect.appendChild(option);
        tamilVoiceSelect.disabled = true;
        previewTamilVoiceBtn.disabled = true;
        return;
    }

    voices.forEach((voice) => {
        const option = document.createElement("option");
        option.value = voice;
        option.textContent = `${voice === "female" ? "Female" : "Male"} · Kuyil`;
        tamilVoiceSelect.appendChild(option);
    });
    tamilVoiceSelect.disabled = false;
    tamilVoiceSelect.value = voices.includes(voicePreferences.tamil_voice)
        ? voicePreferences.tamil_voice
        : voices[0];
    previewTamilVoiceBtn.disabled = false;
}

function renderTamilModelOptions(models = ttsStatus.tamil_model_sizes) {
    tamilModelSelect.replaceChildren();
    models.forEach((model) => {
        const option = document.createElement("option");
        option.value = model.id;
        option.textContent = `Kuyil ${model.id} · ${model.ready ? "ready" : "run setup first"}`;
        option.disabled = !model.ready;
        tamilModelSelect.appendChild(option);
    });
    tamilModelSelect.disabled = models.length === 0;
    tamilModelSelect.value = models.some((model) => model.id === voicePreferences.tamil_model_size)
        ? voicePreferences.tamil_model_size
        : (models.find((model) => model.id === "1.4m")?.id || models[0]?.id || "1.4m");
    previewTamilVoiceBtn.disabled = !models.some((model) => model.id === tamilModelSelect.value && model.ready)
        || !ttsStatus.tamil_voices.length;
}

function applySpeechPreferences(settings, currentTtsStatus = ttsStatus) {
    voicePreferences = {
        english_voice: typeof settings.english_voice === "string" ? settings.english_voice : "bm_fable",
        tamil_voice: settings.tamil_voice === "female" ? "female" : "male",
        tamil_model_size: ["1.4m", "5m", "20m"].includes(settings.tamil_model_size)
            ? settings.tamil_model_size
            : "1.4m",
        speech_rate: Math.min(1.5, Math.max(0.75, Number(settings.speech_rate) || 1)),
    };
    speechRateInput.value = String(voicePreferences.speech_rate);
    renderSpeechRateValue();
    renderEnglishVoiceOptions(currentTtsStatus.english_voices || []);
    renderTamilVoiceOptions(currentTtsStatus.tamil_voices || []);
    renderTamilModelOptions(currentTtsStatus.tamil_model_sizes || []);
}

async function loadVoicePreferences() {
    const [settingsResponse, ttsResponse] = await Promise.all([
        fetch("/settings", { cache: "no-store" }),
        fetch("/tts/status", { cache: "no-store" }),
    ]);
    if (!settingsResponse.ok) throw new Error("Unable to load local voice preferences.");
    const settings = await settingsResponse.json();
    ttsStatus = ttsResponse.ok ? await ttsResponse.json() : ttsStatus;
    appSettings = { ...appSettings, ...settings };
    applySpeechPreferences(settings, ttsStatus);
    const bothVoicesReady = ttsStatus.english_ready && ttsStatus.tamil_ready;
    voicePreferencesStatus.textContent = bothVoicesReady
        ? "English and Tamil voices are installed locally. Speech works offline."
        : "Run setup_tts_model.bat once while online to install the offline voices and compare Kuyil sizes.";
    voicePreferencesStatus.dataset.state = bothVoicesReady ? "ready" : "info";
}

async function saveSpeechPreference(changes) {
    voicePreferencesStatus.textContent = "Saving voice preferences locally…";
    delete voicePreferencesStatus.dataset.state;
    try {
        const settings = await updateLocalSettings(changes);
        applySpeechPreferences(settings, ttsStatus);
        voicePreferencesStatus.textContent = "Voice preferences saved in local app data.";
    } catch (error) {
        applySpeechPreferences(appSettings, ttsStatus);
        voicePreferencesStatus.textContent = error.message || "Unable to save voice preferences.";
        voicePreferencesStatus.dataset.state = "error";
    }
}

englishVoiceSelect.addEventListener("change", () => {
    voicePreferences.english_voice = englishVoiceSelect.value;
    void saveSpeechPreference({ english_voice: englishVoiceSelect.value });
});

tamilVoiceSelect.addEventListener("change", () => {
    voicePreferences.tamil_voice = tamilVoiceSelect.value;
    void saveSpeechPreference({ tamil_voice: tamilVoiceSelect.value });
});

tamilModelSelect.addEventListener("change", () => {
    voicePreferences.tamil_model_size = tamilModelSelect.value;
    void saveSpeechPreference({ tamil_model_size: tamilModelSelect.value });
});

previewEnglishVoiceBtn.dataset.idleText = "Preview";
previewEnglishVoiceBtn.dataset.idleAria = "Preview selected English voice";
previewEnglishVoiceBtn.addEventListener("click", () => {
    speakReply(
        "Good evening. All systems are ready. I can help you with your projects, answer questions, and read longer replies clearly.",
        "english",
        previewEnglishVoiceBtn,
        voicePreferencesPanel,
    );
});

previewTamilVoiceBtn.dataset.idleText = "Preview";
previewTamilVoiceBtn.dataset.idleAria = "Preview selected Tamil voice";
previewTamilVoiceBtn.addEventListener("click", () => {
    speakReply(
        "வணக்கம்! இது நீங்கள் தேர்ந்தெடுத்த தமிழ் குரல்.",
        "tamil",
        previewTamilVoiceBtn,
        voicePreferencesPanel,
    );
});

speechRateInput.addEventListener("input", renderSpeechRateValue);
speechRateInput.addEventListener("change", () => {
    void saveSpeechPreference({ speech_rate: Number(speechRateInput.value) });
});

const settingsOverlay = document.getElementById("settingsOverlay");
const settingsFeedback = document.getElementById("settingsFeedback");
const memoryList = document.getElementById("memoryList");
const memoryEnabledToggle = document.getElementById("memoryEnabledToggle");
const personalProfileText = document.getElementById("personalProfileText");
const personalBehaviorText = document.getElementById("personalBehaviorText");
const profileEnabledToggle = document.getElementById("profileEnabledToggle");
const personalProfileStatus = document.getElementById("personalProfileStatus");

function setSettingsFeedback(text, isError = false) {
    settingsFeedback.textContent = text;
    settingsFeedback.style.color = isError ? "#e29a89" : "";
}

async function loadMemories() {
    const response = await fetch("/memory", { cache: "no-store" });
    if (!response.ok) throw new Error("Unable to load local memories.");
    const data = await response.json();
    appSettings.memory_enabled = data.enabled;
    memoryEnabledToggle.checked = data.enabled;
    renderMemories(data.memories);
}

async function loadPersonalProfile() {
    const response = await fetch("/profile", { cache: "no-store" });
    if (!response.ok) throw new Error("Unable to load your local profile.");
    const profile = await response.json();
    personalProfileText.value = profile.profile || "";
    personalBehaviorText.value = profile.behavior || "";
    profileEnabledToggle.checked = Boolean(profile.enabled);
}

function readProfileForm() {
    return {
        profile: personalProfileText.value,
        behavior: personalBehaviorText.value,
        enabled: profileEnabledToggle.checked,
    };
}

async function savePersonalProfile() {
    const response = await fetch("/profile", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readProfileForm()),
    });
    if (!response.ok) {
        let message = "Unable to save your profile locally.";
        try {
            message = (await response.json()).detail || message;
        } catch {
            // Keep the local save error if the response wasn't JSON.
        }
        throw new Error(message);
    }
    return response.json();
}

function renderMemories(items) {
    memoryList.replaceChildren();
    if (!items.length) {
        const empty = document.createElement("div");
        empty.className = "memory-empty";
        empty.textContent = appSettings.memory_enabled
            ? "No saved memories yet. Useful details you share may appear here."
            : "Memory is off. Your existing memories will stay here until you delete them.";
        memoryList.appendChild(empty);
        return;
    }

    items.forEach((memory) => {
        const row = document.createElement("article");
        row.className = "memory-row";
        const content = document.createElement("div");
        content.className = "memory-row-content";
        const text = document.createElement("span");
        text.textContent = memory.content;
        const meta = document.createElement("small");
        meta.className = "memory-row-meta";
        row.classList.toggle("credential-like", Boolean(memory.credential_like));
        const metaParts = [memory.is_sensitive
            ? `${memory.category} · approved sensitive memory`
            : memory.category];
        if (memory.credential_like) metaParts.push("Credential-like value · review and delete if unwanted");
        meta.textContent = metaParts.join(" · ");
        content.append(text, meta);

        const actions = document.createElement("div");
        actions.className = "memory-row-actions";
        const editButton = document.createElement("button");
        editButton.type = "button";
        editButton.textContent = "Edit";
        editButton.addEventListener("click", () => beginMemoryEdit(memory, row));
        const deleteButton = document.createElement("button");
        deleteButton.type = "button";
        deleteButton.textContent = "Delete";
        deleteButton.addEventListener("click", async () => {
            const response = await fetch(`/memory/${memory.id}`, { method: "DELETE" });
            if (!response.ok) return setSettingsFeedback("Unable to delete that memory.", true);
            await loadMemories();
            setSettingsFeedback("Memory deleted from this device.");
        });
        actions.append(editButton, deleteButton);
        row.append(content, actions);
        memoryList.appendChild(row);
    });
}

function beginMemoryEdit(memory, row) {
    row.replaceChildren();
    const input = document.createElement("input");
    input.className = "memory-edit-input";
    input.maxLength = 240;
    input.value = memory.content;
    input.setAttribute("aria-label", "Edit saved memory");
    const actions = document.createElement("div");
    actions.className = "memory-row-actions";
    const save = document.createElement("button");
    save.type = "button";
    save.textContent = "Save";
    const submitEdit = async (approvedSensitive) => {
        const response = await fetch(`/memory/${memory.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ content: input.value, approved_sensitive: approvedSensitive }),
        });
        if (!response.ok) {
            let detail = "That edit could not be saved. Check for a duplicate memory.";
            try {
                detail = (await response.json()).detail || detail;
            } catch {
                // Keep the general edit error if the response wasn't JSON.
            }
            if (detail.toLowerCase().includes("sensitive") && !approvedSensitive) {
                if (confirm("This edit may contain sensitive information. Save it locally?")) {
                    await submitEdit(true);
                }
                return;
            }
            setSettingsFeedback(detail, true);
            return;
        }
        await loadMemories();
        setSettingsFeedback("Memory updated locally.");
    };
    save.addEventListener("click", () => submitEdit(memory.is_sensitive));
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.textContent = "Cancel";
    cancel.addEventListener("click", loadMemories);
    actions.append(save, cancel);
    row.append(input, actions);
    input.focus();
    input.select();
}

function openSettings() {
    settingsOverlay.hidden = false;
    setSettingsFeedback("");
    loadMemories().catch((error) => setSettingsFeedback(error.message, true));
    loadVoicePreferences().catch((error) => {
        voicePreferencesStatus.textContent = error.message || "Unable to load local voice preferences.";
        voicePreferencesStatus.dataset.state = "error";
    });
    loadPersonalProfile().catch((error) => {
        personalProfileStatus.textContent = error.message;
    });
    document.getElementById("settingsCloseBtn").focus();
}

document.getElementById("savePersonalProfileBtn").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    personalProfileStatus.textContent = "Saving your profile to this device…";
    try {
        await savePersonalProfile();
        personalProfileStatus.textContent = "Your profile and response preferences were saved locally.";
    } catch (error) {
        personalProfileStatus.textContent = error.message || "Unable to save your profile.";
    } finally {
        button.disabled = false;
    }
});

profileEnabledToggle.addEventListener("change", async () => {
    const requestedValue = profileEnabledToggle.checked;
    profileEnabledToggle.disabled = true;
    personalProfileStatus.textContent = requestedValue
        ? "Enabling your profile for local replies…"
        : "Disabling profile context for new replies…";
    try {
        await savePersonalProfile();
        personalProfileStatus.textContent = requestedValue
            ? "Your profile will be included in local replies."
            : "Your profile is saved locally but won’t be included in replies.";
    } catch (error) {
        profileEnabledToggle.checked = !requestedValue;
        personalProfileStatus.textContent = error.message || "Unable to update profile use.";
    } finally {
        profileEnabledToggle.disabled = false;
    }
});

document.getElementById("clearPersonalProfileBtn").addEventListener("click", async () => {
    if (!confirm("Clear your personal profile and response preferences from this device? Saved memories and chats will remain.")) return;
    const button = document.getElementById("clearPersonalProfileBtn");
    button.disabled = true;
    personalProfileStatus.textContent = "Clearing your profile from this device…";
    try {
        const response = await fetch("/profile", { method: "DELETE" });
        if (!response.ok) throw new Error("Unable to clear your profile.");
        const result = await response.json();
        personalProfileText.value = result.profile || "";
        personalBehaviorText.value = result.behavior || "";
        profileEnabledToggle.checked = Boolean(result.enabled);
        personalProfileStatus.textContent = "Personal profile and response preferences cleared. Saved memories and chats remain.";
    } catch (error) {
        personalProfileStatus.textContent = error.message || "Unable to clear your profile.";
    } finally {
        button.disabled = false;
    }
});

function closeSettings() {
    settingsOverlay.hidden = true;
    document.getElementById("memorySettingsBtn").focus();
}

document.getElementById("memorySettingsBtn").addEventListener("click", openSettings);
document.getElementById("settingsCloseBtn").addEventListener("click", closeSettings);
settingsOverlay.addEventListener("click", (event) => {
    if (event.target === settingsOverlay) closeSettings();
});
document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !settingsOverlay.hidden) closeSettings();
});

memoryEnabledToggle.addEventListener("change", async () => {
    const enabled = memoryEnabledToggle.checked;
    try {
        await updateLocalSettings({ memory_enabled: enabled });
        if (!enabled) {
            clearPendingCandidates();
            discardProfileDraft(false);
            profileImportController?.abort();
        }
        await loadMemories();
        setSettingsFeedback(enabled ? "Memory is on." : "Memory is off. Saved notes remain on this device.");
    } catch (error) {
        memoryEnabledToggle.checked = !enabled;
        setSettingsFeedback(error.message, true);
    }
});

document.getElementById("clearMemoryBtn").addEventListener("click", async () => {
    if (!confirm("Delete every saved memory from this device?")) return;
    const response = await fetch("/memory", { method: "DELETE" });
    if (!response.ok) return setSettingsFeedback("Unable to clear local memory.", true);
    clearPendingCandidates();
    discardProfileDraft(false);
    profileImportController?.abort();
    await loadMemories();
    setSettingsFeedback("All saved memories were deleted from this device.");
});

function clearPendingCandidates() {
    pendingSensitiveMemories.clear();
    document.querySelectorAll(".memory-candidate").forEach((card) => card.remove());
}

const profileImportToggle = document.getElementById("profileImportToggle");
const profileImportPanel = document.getElementById("profileImportPanel");
const profileExportInput = document.getElementById("profileExportFile");
const profileImportStatus = document.getElementById("profileImportStatus");
const profileDraftPanel = document.getElementById("profileDraftPanel");
const profileDraftList = document.getElementById("profileDraftList");
const profileAnalyzeBtn = document.getElementById("profileAnalyzeBtn");
const saveProfileDraftBtn = document.getElementById("saveProfileDraftBtn");

profileImportToggle.addEventListener("click", () => {
    const opening = profileImportPanel.hidden;
    profileImportPanel.hidden = !opening;
    profileImportToggle.setAttribute("aria-expanded", String(opening));
});

profileExportInput.addEventListener("change", () => {
    const file = profileExportInput.files?.[0];
    document.getElementById("profileExportName").textContent = file?.name || "No export selected";
});

function discardProfileDraft(showMessage = true) {
    profileImportDraft = null;
    profileDraftList.replaceChildren();
    profileDraftPanel.hidden = true;
    if (showMessage) profileImportStatus.textContent = "Temporary profile draft discarded.";
}

function renderProfileDraft(draft) {
    profileImportDraft = draft;
    profileDraftList.replaceChildren();
    const items = Array.isArray(draft.items) ? draft.items : [];
    const safeCount = items.filter((item) => !item.is_sensitive && !item.already_saved).length;
    const sensitiveCount = items.filter((item) => item.is_sensitive && !item.already_saved).length;
    const conflictCount = items.filter((item) => item.conflict || item.conflicts_with?.length).length;
    const summaryParts = [
        `${items.length} suggestions`,
        `${safeCount} new non-sensitive`,
        `${sensitiveCount} sensitive`,
    ];
    if (conflictCount) summaryParts.push(`${conflictCount} possible conflicts`);
    if (draft.excluded_credentials) summaryParts.push(`${draft.excluded_credentials} credential-like suggestions excluded`);
    document.getElementById("profileDraftSummary").textContent = summaryParts.join(" · ");

    if (!items.length) {
        const empty = document.createElement("div");
        empty.className = "memory-empty";
        empty.textContent = "No stable personal details were found. You can paste memories or instructions and try again.";
        profileDraftList.appendChild(empty);
        document.getElementById("saveProfileDraftBtn").disabled = true;
    } else {
        document.getElementById("saveProfileDraftBtn").disabled = false;
        items.forEach((item) => {
            const row = document.createElement("article");
            row.className = "profile-draft-item";
            row.dataset.draftId = item.id;
            row.dataset.sensitive = String(Boolean(item.is_sensitive));
            row.dataset.duplicate = String(Boolean(item.already_saved));
            row.dataset.conflict = String(Boolean(item.conflict) || Boolean(item.conflicts_with?.length));

            const checkbox = document.createElement("input");
            checkbox.type = "checkbox";
            checkbox.setAttribute("aria-label", `Select profile detail: ${item.content}`);
            checkbox.checked = false;
            checkbox.disabled = Boolean(item.already_saved);

            const content = document.createElement("div");
            content.className = "profile-draft-content";
            const fact = document.createElement("textarea");
            fact.className = "profile-draft-fact";
            fact.maxLength = 240;
            fact.value = item.content;
            fact.setAttribute("aria-label", "Edit this profile detail");

            const meta = document.createElement("div");
            meta.className = "profile-draft-meta";
            const category = document.createElement("span");
            category.className = "profile-draft-tag";
            category.textContent = item.category || "fact";
            meta.appendChild(category);
            if (item.is_sensitive) {
                const tag = document.createElement("span");
                tag.className = "profile-draft-tag sensitive";
                tag.textContent = "Sensitive · approval required";
                meta.appendChild(tag);
            }
            if (item.already_saved) {
                const tag = document.createElement("span");
                tag.className = "profile-draft-tag";
                tag.textContent = "Already saved";
                meta.appendChild(tag);
            }
            if (item.conflict || item.conflicts_with?.length) {
                const tag = document.createElement("span");
                tag.className = "profile-draft-tag warning";
                tag.textContent = "Possible conflict · compare before selecting";
                meta.appendChild(tag);
            }
            (item.conflicts_with || []).forEach((existing) => {
                const conflict = document.createElement("small");
                conflict.textContent = "May differ from saved detail: " + existing.content;
                meta.appendChild(conflict);
            });
            const sources = document.createElement("small");
            const sourceLabels = (item.sources || []).slice(0, 3).map((source) => {
                const date = source.date ? ` · ${source.date}` : "";
                return `${source.title}${date}`;
            });
            sources.textContent = sourceLabels.length ? `Source: ${sourceLabels.join("; ")}` : "Source not identified";
            meta.appendChild(sources);

            content.append(fact, meta);
            row.append(checkbox, content);
            profileDraftList.appendChild(row);
        });
    }

    profileDraftPanel.hidden = false;
}

document.getElementById("selectSafeProfileBtn").addEventListener("click", () => {
    profileDraftList.querySelectorAll(".profile-draft-item").forEach((row) => {
        const include = row.dataset.sensitive !== "true"
            && row.dataset.duplicate !== "true"
            && row.dataset.conflict !== "true";
        row.querySelector('input[type="checkbox"]').checked = include;
    });
});

document.getElementById("clearProfileSelectionBtn").addEventListener("click", () => {
    profileDraftList.querySelectorAll('input[type="checkbox"]').forEach((checkbox) => {
        checkbox.checked = false;
    });
});

profileAnalyzeBtn.addEventListener("click", async () => {
    const file = profileExportInput.files?.[0];
    const supplemental = document.getElementById("profileSupplementalText").value.trim();
    if (!file && !supplemental) {
        profileImportStatus.textContent = "Choose an export ZIP or paste memories/instructions first.";
        return;
    }
    if (!appSettings.memory_enabled) {
        profileImportStatus.textContent = "Turn on local memory before importing a profile.";
        return;
    }

    discardProfileDraft(false);
    profileAnalyzeBtn.disabled = true;
    profileAnalyzeBtn.textContent = "Reviewing locally…";
    profileImportStatus.textContent = "Reading the export locally…";
    const controller = new AbortController();
    profileImportController = controller;
    const formData = new FormData();
    if (file) formData.append("archive", file, file.name);
    formData.append("supplied_text", supplemental);
    formData.append("requested_model", modelSelect.value || savedModel() || "");

    try {
        const response = await fetch("/profile/import/preview", {
            method: "POST",
            body: formData,
            signal: controller.signal,
        });
        if (!response.ok) {
            let detail = "The profile import could not be started.";
            try {
                detail = (await response.json()).detail || detail;
            } catch {
                // Keep the generic import error.
            }
            throw new Error(detail);
        }

        let result = null;
        await readSseStream(response, (eventName, data) => {
            if (eventName === "progress") {
                profileImportStatus.textContent = data.message || "Reviewing the export locally…";
            } else if (eventName === "error") {
                throw new Error(data.message || "assistant couldn't create the profile draft.");
            } else if (eventName === "result") {
                result = data;
            }
        });
        if (!result) throw new Error("The profile review ended before a draft was ready.");
        renderProfileDraft(result);
        profileExportInput.value = "";
        document.getElementById("profileExportName").textContent = "Export processed; the original download was not changed";
        document.getElementById("profileSupplementalText").value = "";
        profileImportStatus.textContent = result.items.length
            ? "Review each suggestion. Nothing is saved until you select details and confirm."
            : "No profile details were found in the imported text.";
    } catch (error) {
        profileImportStatus.textContent = error.name === "AbortError"
            ? "Profile review stopped."
            : (error.message || "Profile import failed. Try again.");
    } finally {
        if (profileImportController === controller) profileImportController = null;
        profileAnalyzeBtn.disabled = false;
        profileAnalyzeBtn.textContent = "Review profile locally";
    }
});

saveProfileDraftBtn.addEventListener("click", async () => {
    if (!profileImportDraft) return;
    const rows = Array.from(profileDraftList.querySelectorAll(".profile-draft-item"));
    const selected = rows.filter((row) => row.querySelector('input[type="checkbox"]').checked);
    if (!selected.length) {
        profileImportStatus.textContent = "Select at least one detail to save.";
        return;
    }

    const selectedConflicts = selected.filter((row) => row.dataset.conflict === "true").length;
    if (selectedConflicts && !confirm(`Save ${selectedConflicts} detail${selectedConflicts === 1 ? "" : "s"} flagged as possibly conflicting? Please compare them with the saved details first.`)) return;

    const selectedSensitive = selected.filter((row) => row.dataset.sensitive === "true").length;
    if (selectedSensitive && !confirm(`Save ${selectedSensitive} sensitive ${selectedSensitive === 1 ? "detail" : "details"} to local memory?`)) return;

    const items = selected.map((row) => {
        const sourceItem = profileImportDraft.items.find((item) => item.id === row.dataset.draftId);
        const content = row.querySelector(".profile-draft-fact").value.trim();
        const isSensitive = Boolean(sourceItem?.is_sensitive);
        return {
            content,
            category: sourceItem?.category || "fact",
            is_sensitive: isSensitive,
            approved_sensitive: isSensitive,
        };
    });
    saveProfileDraftBtn.disabled = true;
    profileImportStatus.textContent = "Saving approved details locally…";
    try {
        let response = await fetch("/memory/import", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ items, memory_revision: profileImportDraft.memory_revision }),
        });
        if (!response.ok) {
            let detail = "The selected profile details could not be saved.";
            try {
                detail = (await response.json()).detail || detail;
            } catch {
                // Keep the generic local save error.
            }
            if (detail.toLowerCase().includes("sensitive") && !selectedSensitive) {
                if (confirm("An edited detail may be sensitive. Save the selected details locally?")) {
                    items.forEach((item) => { item.approved_sensitive = true; });
                    response = await fetch("/memory/import", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ items, memory_revision: profileImportDraft.memory_revision }),
                    });
                } else {
                    profileImportStatus.textContent = detail;
                    return;
                }
            }
            if (!response.ok) {
                let retryDetail = detail;
                try {
                    retryDetail = (await response.json()).detail || retryDetail;
                } catch {
                    // Keep the previous local save error.
                }
                throw new Error(retryDetail);
            }
        }
        const result = await response.json();
        profileImportStatus.textContent = `Saved ${result.saved} details locally${result.duplicates ? ` · skipped ${result.duplicates} duplicates` : ""}.`;
        discardProfileDraft(false);
        await loadMemories();
    } catch (error) {
        profileImportStatus.textContent = error.message || "The approved details could not be saved.";
    } finally {
        saveProfileDraftBtn.disabled = false;
    }
});

document.getElementById("discardProfileDraftBtn").addEventListener("click", () => discardProfileDraft());

function appendInlineMarkdown(parent, text) {
    const pattern = /`([^`]+)`|\*\*([^*]+)\*\*|__([^_]+)__|\*([^*]+)\*|_([^_]+)_|\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)|【([^】]+)】/g;
    let cursor = 0;
    let match;

    while ((match = pattern.exec(text)) !== null) {
        if (match.index > cursor) {
            parent.appendChild(document.createTextNode(text.slice(cursor, match.index)));
        }

        let node;
        if (match[1] !== undefined) {
            node = document.createElement("code");
            node.textContent = match[1];
        } else if (match[2] !== undefined || match[3] !== undefined) {
            node = document.createElement("strong");
            node.textContent = match[2] ?? match[3];
        } else if (match[4] !== undefined || match[5] !== undefined) {
            node = document.createElement("em");
            node.textContent = match[4] ?? match[5];
        } else if (match[8] !== undefined) {
            node = document.createElement("span");
            node.className = "source-citation";
            node.textContent = match[8];
            node.setAttribute("aria-label", `File source: ${match[8]}`);
        } else {
            node = document.createElement("a");
            node.textContent = match[6];
            node.href = match[7];
            node.target = "_blank";
            node.rel = "noopener noreferrer";
        }
        parent.appendChild(node);
        cursor = pattern.lastIndex;
    }

    if (cursor < text.length) {
        parent.appendChild(document.createTextNode(text.slice(cursor)));
    }
}

function isMarkdownBlockStart(line) {
    return /^\s*```/.test(line)
        || /^\s{0,3}#{1,6}\s+/.test(line)
        || /^\s{0,3}>/.test(line)
        || /^\s*([-*_]\s*){3,}$/.test(line)
        || /^\s*[-*+]\s+/.test(line)
        || /^\s*\d+\.\s+/.test(line);
}

function addCodeBlock(parent, codeText, language) {
    const wrapper = document.createElement("div");
    wrapper.className = "code-block";

    const toolbar = document.createElement("div");
    toolbar.className = "code-toolbar";
    const languageLabel = document.createElement("span");
    languageLabel.textContent = language || "Code";
    const copyButton = document.createElement("button");
    copyButton.type = "button";
    copyButton.className = "code-copy";
    copyButton.textContent = "Copy code";
    copyButton.addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(codeText);
            copyButton.textContent = "Copied";
            setTimeout(() => { copyButton.textContent = "Copy code"; }, 1200);
        } catch {
            copyButton.textContent = "Copy unavailable";
        }
    });
    toolbar.append(languageLabel, copyButton);

    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = codeText;
    pre.appendChild(code);
    wrapper.append(toolbar, pre);
    parent.appendChild(wrapper);
}

function renderMarkdown(container, text) {
    container.replaceChildren();
    const lines = String(text).replace(/\r/g, "").split("\n");
    let index = 0;

    while (index < lines.length) {
        const line = lines[index];
        if (!line.trim()) {
            index += 1;
            continue;
        }

        const fence = line.match(/^\s*```\s*([\w#+.-]*)\s*$/);
        if (fence) {
            const codeLines = [];
            index += 1;
            while (index < lines.length && !/^\s*```\s*$/.test(lines[index])) {
                codeLines.push(lines[index]);
                index += 1;
            }
            if (index < lines.length) index += 1;
            addCodeBlock(container, codeLines.join("\n"), fence[1]);
            continue;
        }

        const heading = line.match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
        if (heading) {
            const element = document.createElement(`h${Math.min(heading[1].length, 4)}`);
            appendInlineMarkdown(element, heading[2]);
            container.appendChild(element);
            index += 1;
            continue;
        }

        if (/^\s*([-*_]\s*){3,}$/.test(line)) {
            container.appendChild(document.createElement("hr"));
            index += 1;
            continue;
        }

        if (/^\s{0,3}>/.test(line)) {
            const quote = document.createElement("blockquote");
            while (index < lines.length && /^\s{0,3}>/.test(lines[index])) {
                if (quote.childNodes.length) quote.appendChild(document.createElement("br"));
                appendInlineMarkdown(quote, lines[index].replace(/^\s{0,3}>\s?/, ""));
                index += 1;
            }
            container.appendChild(quote);
            continue;
        }

        const listStart = line.match(/^\s*([-*+]|\d+\.)\s+(.+)$/);
        if (listStart) {
            const ordered = /^\d/.test(listStart[1]);
            const list = document.createElement(ordered ? "ol" : "ul");
            while (index < lines.length) {
                const itemMatch = lines[index].match(/^\s*([-*+]|\d+\.)\s+(.+)$/);
                if (!itemMatch || /^\d/.test(itemMatch[1]) !== ordered) break;
                const item = document.createElement("li");
                appendInlineMarkdown(item, itemMatch[2]);
                list.appendChild(item);
                index += 1;
            }
            container.appendChild(list);
            continue;
        }

        const paragraph = document.createElement("p");
        const paragraphLines = [];
        while (index < lines.length && lines[index].trim() && !isMarkdownBlockStart(lines[index])) {
            paragraphLines.push(lines[index]);
            index += 1;
        }
        if (!paragraphLines.length) {
            paragraphLines.push(lines[index]);
            index += 1;
        }
        paragraphLines.forEach((paragraphLine, lineIndex) => {
            if (lineIndex) paragraph.appendChild(document.createElement("br"));
            appendInlineMarkdown(paragraph, paragraphLine);
        });
        container.appendChild(paragraph);
    }
}

function removeRegenerateActions() {
    document.querySelectorAll(".regenerate-btn").forEach((button) => button.remove());
}

function addAssistantActions(messageDiv, rawText, allowRegenerate = false) {
    const actions = document.createElement("div");
    actions.className = "message-actions";

    const speechKind = speechKindForText(rawText);
    if (speechKind === "tanglish") {
        const speechNote = document.createElement("span");
        speechNote.className = "speech-feedback speech-note";
        speechNote.textContent = "Tanglish stays on screen";
        actions.appendChild(speechNote);
    } else {
        const speakButton = document.createElement("button");
        speakButton.type = "button";
        speakButton.className = "message-action speak-reply-btn";
        speakButton.textContent = "Speak";
        speakButton.setAttribute("aria-label", "Read this reply aloud");
        speakButton.addEventListener("click", () => speakReply(rawText, speechKind, speakButton, actions));
        actions.appendChild(speakButton);
    }

    const copyButton = document.createElement("button");
    copyButton.type = "button";
    copyButton.className = "message-action";
    copyButton.textContent = "Copy";
    copyButton.addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(rawText);
            copyButton.textContent = "Copied";
            setTimeout(() => { copyButton.textContent = "Copy"; }, 1200);
        } catch {
            copyButton.textContent = "Copy unavailable";
        }
    });
    actions.appendChild(copyButton);

    if (allowRegenerate) {
        const regenerateButton = document.createElement("button");
        regenerateButton.type = "button";
        regenerateButton.className = "message-action regenerate-btn";
        regenerateButton.textContent = "Regenerate";
        regenerateButton.addEventListener("click", () => regenerateReply(messageDiv));
        actions.appendChild(regenerateButton);
    }
    messageDiv.appendChild(actions);
    return actions;
}

function addMessage(text, sender, options = {}) {
    const messageDiv = document.createElement("div");
    messageDiv.className = `message ${sender}`;
    messageDiv.dataset.rawText = text;
    if (sender === "assistant" && !options.streaming) {
        renderMarkdown(messageDiv, text);
        addAttachmentChips(messageDiv, options.attachments || []);
        addAssistantActions(messageDiv, text, options.allowRegenerate);
    } else {
        messageDiv.textContent = text;
        addAttachmentChips(messageDiv, options.attachments || []);
    }
    messages.appendChild(messageDiv);
    messages.scrollTop = messages.scrollHeight;
    return messageDiv;
}

function formatBytes(byteCount) {
    if (byteCount < 1024 * 1024) return `${Math.max(1, Math.round(byteCount / 1024))} KB`;
    return `${(byteCount / (1024 * 1024)).toFixed(1)} MB`;
}

function addAttachmentChips(messageDiv, attachments) {
    if (!attachments.length) return;
    const list = document.createElement("div");
    list.className = "message-attachments";
    attachments.forEach((attachment) => {
        const chip = document.createElement("span");
        chip.className = "message-attachment-chip";
        const status = attachment.processing_status || "ready";
        const label = status === "ready" ? "read" : status;
        chip.textContent = `${attachment.file_name} · ${formatBytes(attachment.size_bytes)} · ${label}`;
        if (attachment.warnings?.length) chip.title = attachment.warnings.join(" ");
        list.appendChild(chip);
    });
    messageDiv.appendChild(list);
    addQuestionBankPreviews(messageDiv, attachments);
}

function addQuestionBankPreviews(messageDiv, attachments) {
    attachments.filter((item) => item.question_bank?.units?.length).forEach((attachment) => {
        const overview = attachment.question_bank;
        const card = document.createElement("section");
        card.className = "question-bank-preview";
        card.setAttribute("aria-label", `Question bank summary for ${attachment.file_name}`);

        const title = document.createElement("strong");
        title.className = "question-bank-preview-title";
        title.textContent = "Question bank detected";
        const summary = document.createElement("p");
        summary.className = "question-bank-preview-summary";
        summary.textContent = `${overview.total_questions} questions found in ${attachment.file_name}. Choose a unit and mark value to start.`;
        card.append(title, summary);

        overview.units.forEach((unit) => {
            const unitRow = document.createElement("div");
            unitRow.className = "question-bank-unit";
            const unitTitle = document.createElement("span");
            unitTitle.className = "question-bank-unit-title";
            unitTitle.textContent = `Unit ${unit.unit} · ${unit.question_count} questions`;
            unitRow.appendChild(unitTitle);
            const source = document.createElement("small");
            source.className = "question-bank-unit-source";
            const sourceLabels = (unit.sources || []).slice(0, 3);
            source.textContent = sourceLabels.length ? `Source: ${sourceLabels.join(" · ")}` : "Source location unavailable";
            unitRow.appendChild(source);

            const actions = document.createElement("div");
            actions.className = "question-bank-actions";
            (unit.marks || []).forEach((mark) => {
                const button = document.createElement("button");
                button.type = "button";
                button.textContent = `Answer ${mark.marks}-mark set (${mark.count})`;
                button.title = `Answer all ${mark.count} ${mark.marks}-mark questions from Unit ${unit.unit}`;
                button.addEventListener("click", () => {
                    messageInput.value = `Answer all ${mark.marks}-mark questions in Unit ${unit.unit} from the attached question bank. Use simple exam-ready bullet points, repeat each question as a heading, cite each source, and stop after Unit ${unit.unit}.`;
                    messageInput.focus();
                    void sendMessage();
                });
                actions.appendChild(button);
            });
            unitRow.appendChild(actions);
            card.appendChild(unitRow);
        });
        messageDiv.appendChild(card);
    });
}

function renderAttachmentPreview() {
    attachmentPreview.replaceChildren();
    attachmentPreview.hidden = pendingFiles.length === 0 && !attachmentSelectionError;

    pendingFiles.forEach((file, index) => {
        const chip = document.createElement("div");
        chip.className = "pending-attachment";
        const name = document.createElement("span");
        name.textContent = `${file.name} · ${formatBytes(file.size)}`;
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "remove-attachment";
        remove.textContent = "×";
        remove.setAttribute("aria-label", `Remove ${file.name}`);
        remove.addEventListener("click", () => {
            pendingFiles.splice(index, 1);
            attachmentSelectionError = "";
            renderAttachmentPreview();
        });
        chip.append(name, remove);
        attachmentPreview.appendChild(chip);
    });

    if (attachmentSelectionError) {
        const error = document.createElement("span");
        error.className = "attachment-error";
        error.textContent = attachmentSelectionError;
        attachmentPreview.appendChild(error);
    }
}

function addSelectedFiles(chosenFiles) {
    const result = filterAttachmentFiles(chosenFiles, pendingFiles, {
        maxFiles: MAX_ATTACHMENTS,
    });
    pendingFiles = result.files;
    attachmentSelectionError = result.error;
    renderAttachmentPreview();
}

fileInput.addEventListener("change", () => {
    addSelectedFiles(Array.from(fileInput.files || []));
    fileInput.value = "";
});

function hasDraggedFiles(event) {
    return Array.from(event.dataTransfer?.types || []).includes("Files");
}

mainSurface.addEventListener("dragenter", (event) => {
    if (!hasDraggedFiles(event)) return;
    event.preventDefault();
    mainSurface._fileDragDepth = (mainSurface._fileDragDepth || 0) + 1;
    mainSurface.classList.add("drag-over");
    dropOverlay.hidden = false;
});

mainSurface.addEventListener("dragover", (event) => {
    if (!hasDraggedFiles(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
});

mainSurface.addEventListener("dragleave", (event) => {
    if (!hasDraggedFiles(event)) return;
    if (event.relatedTarget && mainSurface.contains(event.relatedTarget)) return;
    mainSurface._fileDragDepth = Math.max(0, (mainSurface._fileDragDepth || 1) - 1);
    if (!mainSurface._fileDragDepth) {
        mainSurface.classList.remove("drag-over");
        dropOverlay.hidden = true;
    }
});

mainSurface.addEventListener("drop", (event) => {
    if (!hasDraggedFiles(event)) return;
    event.preventDefault();
    mainSurface._fileDragDepth = 0;
    mainSurface.classList.remove("drag-over");
    dropOverlay.hidden = true;
    addSelectedFiles(Array.from(event.dataTransfer.files || []));
});

// File drops anywhere in the page must stay in assistant instead of opening in the browser.
document.addEventListener("dragover", (event) => {
    if (hasDraggedFiles(event)) event.preventDefault();
});
document.addEventListener("drop", (event) => {
    if (hasDraggedFiles(event)) event.preventDefault();
});

async function loadAttachmentStatus() {
    try {
        const response = await fetch("/attachments/status", { cache: "no-store" });
        if (!response.ok) throw new Error("Unable to check local OCR readiness");
        const status = await response.json();
        const ocr = status.ocr || {};
        ocrStatusLabel = ocr.ready ? "OCR ready" : "OCR setup: see setup_ocr.bat";
        attachmentStatus.textContent = ocrStatusLabel;
        attachmentStatus.title = ocr.ready
            ? "Local English and Tamil OCR is ready for scanned PDFs and images."
            : (ocr.setup || "Run setup_ocr.bat to check local OCR installation.");
        attachmentStatus.dataset.state = ocr.ready ? "ready" : "setup";
    } catch (error) {
        attachmentStatus.textContent = "OCR status unavailable";
        attachmentStatus.title = "The local OCR readiness check could not be loaded.";
        attachmentStatus.dataset.state = "setup";
        console.error(error);
    }
}

function estimateProcessingSeconds(file) {
    const extension = file.name.toLowerCase().split(".").pop();
    const media = ["mp3", "wav", "m4a", "aac", "flac", "ogg", "opus", "mp4", "m4v", "mov", "mkv", "webm", "avi"];
    const megabytes = file.size / (1024 * 1024);
    const multiplier = media.includes(extension) ? 4 : 1.8;
    return Math.max(1, Math.ceil(megabytes * multiplier));
}

async function confirmLargeFileProcessing(files) {
    const estimate = files.reduce((total, file) => total + estimateProcessingSeconds(file), 0);
    if (estimate < LARGE_FILE_CONFIRMATION_SECONDS) return true;
    const names = files.map((file) => `• ${file.name} · ${formatBytes(file.size)}`).join("\n");
    return window.confirm(
        `This local analysis may take about ${estimate} seconds.\n\n${names}\n\n` +
        "Files stay on this device. Continue reading them locally?"
    );
}

async function processUploadedAttachments(chatId, attachments) {
    if (!attachments.length) return attachments;
    const controller = new AbortController();
    processingController = controller;
    processingRequestId = crypto.randomUUID().replaceAll("-", "");
    processingChatId = chatId;
    sendBtn.disabled = false;
    sendBtn.textContent = "Cancel reading";
    sendBtn.classList.add("stop-generation");
    attachmentStatus.textContent = "Preparing local file readers…";
    attachmentStatus.dataset.state = "processing";
    let completed = false;
    try {
        const response = await fetch(`/chats/${chatId}/attachments/process`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            signal: controller.signal,
            body: JSON.stringify({
                attachments: attachments.map((item) => item.id),
                request_id: processingRequestId,
            }),
        });
        if (!response.ok) {
            let detail = "assistant couldn't read those files locally.";
            try { detail = (await response.json()).detail || detail; } catch { /* use local fallback */ }
            throw new Error(detail);
        }
        await readSseStream(response, (eventName, data) => {
            if (eventName === "file_status") {
                attachmentStatus.textContent = data.message || `Reading ${data.file_name || "file"} locally…`;
                if (data.id) {
                    const target = attachments.find((item) => Number(item.id) === Number(data.id));
                    if (target) {
                        target.processing_status = data.status || target.processing_status;
                        target.source_count = data.source_count ?? target.source_count;
                        target.warnings = data.warnings || target.warnings || [];
                        target.question_bank = data.question_bank || target.question_bank || null;
                    }
                }
            } else if (eventName === "error") {
                throw new Error(data.message || "assistant couldn't read those files locally.");
            } else if (eventName === "done") {
                completed = true;
            }
        });
        if (!completed) throw new Error("The file-reading stream ended before it finished.");
        return attachments;
    } finally {
        if (processingController === controller) {
            processingController = null;
            processingRequestId = "";
            processingChatId = null;
        }
        attachmentStatus.textContent = ocrStatusLabel;
        attachmentStatus.dataset.state = ocrStatusLabel === "OCR ready" ? "ready" : "setup";
    }
}

function addRetryNotice(text, retryRequest) {
    const notice = document.createElement("div");
    notice.className = "message assistant message-notice";
    const copy = document.createElement("span");
    copy.textContent = text;
    const retryButton = document.createElement("button");
    retryButton.type = "button";
    retryButton.className = "notice-retry";
    retryButton.textContent = "Try again";
    retryButton.addEventListener("click", () => {
        notice.remove();
        runChatStream(retryRequest);
    });
    notice.append(copy, retryButton);
    messages.appendChild(notice);
    messages.scrollTop = messages.scrollHeight;
}

function appendSseBlock(block, onEvent) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    onEvent(eventName, JSON.parse(dataLines.join("\n")));
}

async function readSseStream(response, onEvent) {
    if (!response.body) throw new Error("The local response stream is unavailable.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    try {
        while (true) {
            const { value, done } = await reader.read();
            buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
            buffer = buffer.replace(/\r\n/g, "\n");
            let boundary;
            while ((boundary = buffer.indexOf("\n\n")) !== -1) {
                const block = buffer.slice(0, boundary);
                buffer = buffer.slice(boundary + 2);
                if (block.trim()) appendSseBlock(block, onEvent);
            }
            if (done) break;
        }
        if (buffer.trim()) appendSseBlock(buffer, onEvent);
    } catch (error) {
        try {
            await reader.cancel();
        } catch {
            // The fetch may already have been aborted.
        }
        throw error;
    }
}

function resetSendControls() {
    sendBtn.textContent = "Send ↑";
    sendBtn.classList.remove("stop-generation");
    modelSelect.disabled = !modelSelect.options.length || !modelSelect.options[0].value;
}

function renderPendingSensitiveMemories(chatId) {
    document.querySelectorAll(".memory-candidate").forEach((card) => card.remove());
    const candidates = pendingSensitiveMemories.get(String(chatId)) || [];
    candidates.forEach((candidate) => {
        const card = document.createElement("section");
        card.className = "memory-candidate";
        const intro = document.createElement("p");
        intro.textContent = "assistant noticed a sensitive detail that could help in future chats. Save it to this device?";
        const quote = document.createElement("blockquote");
        quote.textContent = candidate;
        const actions = document.createElement("div");
        actions.className = "memory-candidate-actions";
        const saveButton = document.createElement("button");
        saveButton.type = "button";
        saveButton.textContent = "Save locally";
        saveButton.addEventListener("click", async () => {
            saveButton.disabled = true;
            let response;
            try {
                response = await fetch("/memory", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        content: candidate,
                        approved_sensitive: true,
                        source_chat_id: Number(chatId),
                    }),
                });
            } catch {
                response = null;
            }
            if (!response || !response.ok) {
                saveButton.disabled = false;
                const error = document.createElement("p");
                error.textContent = "Could not save. Check that memory is on and try again.";
                card.appendChild(error);
                return;
            }
            removePendingSensitiveMemory(chatId, candidate);
            if (!settingsOverlay.hidden) loadMemories().catch((error) => console.error(error));
        });
        const discardButton = document.createElement("button");
        discardButton.type = "button";
        discardButton.textContent = "Don’t save";
        discardButton.addEventListener("click", () => removePendingSensitiveMemory(chatId, candidate));
        actions.append(saveButton, discardButton);
        card.append(intro, quote, actions);
        messages.appendChild(card);
    });
}

function removePendingSensitiveMemory(chatId, candidate) {
    const key = String(chatId);
    const remaining = (pendingSensitiveMemories.get(key) || []).filter((item) => item !== candidate);
    if (remaining.length) pendingSensitiveMemories.set(key, remaining);
    else pendingSensitiveMemories.delete(key);
    if (String(currentChatId) === key) renderPendingSensitiveMemories(chatId);
}

async function extractMemoriesAfterReply(chatId, message, model, assistantMessage) {
    if (!appSettings.memory_enabled || !chatId || !message) return;
    if (/^\s*(?:=|\/calc\b)/i.test(message)) return;
    try {
        const response = await fetch("/memory/extract", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ chat_id: chatId, message, model }),
        });
        if (!response.ok) return;
        const result = await response.json();
        const safeMemories = Array.isArray(result.saved) ? result.saved : [];
        const sensitive = Array.isArray(result.sensitive) ? result.sensitive : [];

        if (safeMemories.length && assistantMessage.isConnected) {
            const note = document.createElement("div");
            note.className = "memory-saved-note";
            const label = document.createElement("span");
            label.textContent = `Saved ${safeMemories.length} ${safeMemories.length === 1 ? "detail" : "details"} to local memory.`;
            const manage = document.createElement("button");
            manage.type = "button";
            manage.textContent = "Manage";
            manage.addEventListener("click", openSettings);
            note.append(label, manage);
            assistantMessage.appendChild(note);
        }

        if (sensitive.length) {
            const key = String(chatId);
            const existing = pendingSensitiveMemories.get(key) || [];
            const unique = [...new Set([...existing, ...sensitive])].slice(0, 5);
            pendingSensitiveMemories.set(key, unique);
            if (String(currentChatId) === key) renderPendingSensitiveMemories(chatId);
        }
        if (!settingsOverlay.hidden && safeMemories.length) {
            loadMemories().catch((error) => console.error("Unable to refresh saved memories", error));
        }
    } catch (error) {
        console.error("Local memory extraction did not complete", error);
    }
}

async function runChatStream({ message, mode = "new", targetMessage = null, attachments = [] }) {
    if (activeRequest) return;
    const controller = new AbortController();
    const requestState = { controller, showStopNotice: true };
    activeRequest = requestState;
    sendBtn.textContent = "Stop";
    sendBtn.classList.add("stop-generation");
    modelSelect.disabled = true;

    const assistantMessage = addMessage("", "assistant", { streaming: true });
    let completed = false;
    let completedChatId = null;
    let completedModel = null;
    let contextNotice = "";
    let completionNotice = "";
    let responseWasTruncated = false;
    let continuationPrompt = "Continue the previous answer from its first unanswered point. Do not repeat completed material; keep the same format and cite the same sources.";
    let failureMessage = "assistant couldn't finish that reply. You can retry it.";

    try {
        const response = await fetch("/chat/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            signal: controller.signal,
            body: JSON.stringify({
                message,
                chat_id: currentChatId,
                model: modelSelect.value || savedModel(),
                mode,
                attachments,
            }),
        });

        if (!response.ok) {
            let detail = "Local chat request failed.";
            try {
                const data = await response.json();
                detail = data.detail || detail;
            } catch {
                // Keep the generic local error if the server didn't return JSON.
            }
            throw new Error(detail);
        }

        await readSseStream(response, (eventName, data) => {
            if (eventName === "meta") {
                currentChatId = data.chat_id;
                completedChatId = data.chat_id;
                contextNotice = data.context_notice || "";
                if (data.question_bank_scope?.match_count) {
                    const scope = data.question_bank_scope;
                    const unit = scope.requested_unit ? `Unit ${scope.requested_unit}` : "matching questions";
                    const marks = scope.requested_marks ? ` · ${scope.requested_marks} marks` : "";
                    assistantMessage.dataset.toolStatus = `Answering ${unit}${marks} · ${scope.match_count} questions`;
                    assistantMessage.classList.add("tool-running");
                    continuationPrompt = `Continue the previous answer for ${unit}${marks} from the first unanswered question in the attached question bank. Do not repeat completed answers; use simple exam-ready bullet points, cite each source, and finish the remaining questions if possible.`;
                }
            } else if (eventName === "token") {
                assistantMessage.dataset.rawText += data.text;
                assistantMessage.textContent += data.text;
                messages.scrollTop = messages.scrollHeight;
            } else if (eventName === "error") {
                failureMessage = data.message || failureMessage;
                throw new Error(failureMessage);
            } else if (eventName === "tool_status") {
                assistantMessage.dataset.toolStatus = data.message || "Using a local tool…";
                assistantMessage.classList.add("tool-running");
            } else if (eventName === "file_status") {
                attachmentStatus.textContent = data.message || "Analyzing file sections locally…";
                attachmentStatus.dataset.state = "processing";
            } else if (eventName === "done") {
                completed = true;
                completedChatId = data.chat_id || completedChatId;
                completedModel = data.model || modelSelect.value;
                if (data.done_reason === "length") {
                    completionNotice = "This reply reached the local model's response limit and may be incomplete.";
                    responseWasTruncated = true;
                }
                assistantMessage.classList.remove("tool-running");
                attachmentStatus.textContent = ocrStatusLabel;
                attachmentStatus.dataset.state = ocrStatusLabel === "OCR ready" ? "ready" : "setup";
            }
        });

        if (!completed) throw new Error("The reply stream ended before Ollama finished.");

        const finalText = assistantMessage.dataset.rawText || "";
        removeRegenerateActions();
        renderMarkdown(assistantMessage, finalText);
        if (contextNotice) {
            const notice = document.createElement("p");
            notice.className = "context-notice";
            notice.setAttribute("role", "status");
            notice.textContent = contextNotice;
            assistantMessage.appendChild(notice);
        }
        if (completionNotice) {
            const notice = document.createElement("div");
            notice.className = "context-notice context-notice-actions";
            notice.setAttribute("role", "status");
            const copy = document.createElement("span");
            copy.textContent = completionNotice;
            notice.appendChild(copy);
            if (responseWasTruncated) {
                const continueButton = document.createElement("button");
                continueButton.type = "button";
                continueButton.className = "notice-retry";
                continueButton.textContent = "Continue answer";
                continueButton.addEventListener("click", () => {
                    continueButton.disabled = true;
                    void runChatStream({
                        message: continuationPrompt,
                        mode: "new",
                    });
                });
                notice.appendChild(continueButton);
            }
            assistantMessage.appendChild(notice);
        }
        const actions = addAssistantActions(assistantMessage, finalText, true);
        if (voiceModeEnabled) {
            const speechKind = speechKindForText(finalText);
            if (speechKind === "tanglish") {
                setVoiceStatus("Tanglish reply left on screen; speech is skipped.");
            } else {
                const speakButton = actions.querySelector(".speak-reply-btn");
                if (speakButton) void speakReply(finalText, speechKind, speakButton, actions, true);
            }
        }
        if (targetMessage) targetMessage.remove();
        loadChats().catch((error) => console.error("Unable to refresh chat list", error));
    } catch (error) {
        assistantMessage.remove();
        if (error.name === "AbortError") {
            if (requestState.showStopNotice) {
                addRetryNotice("Generation stopped. The user message is saved locally.", {
                    message,
                    mode: "retry",
                    targetMessage,
                });
            }
        } else {
            removeRegenerateActions();
            addRetryNotice(error.message || failureMessage, {
                message,
                mode: "retry",
                targetMessage,
            });
        }
        console.error(error);
    } finally {
        if (activeRequest === requestState) activeRequest = null;
        resetSendControls();
        attachmentStatus.textContent = ocrStatusLabel;
        attachmentStatus.dataset.state = ocrStatusLabel === "OCR ready" ? "ready" : "setup";
    }

    if (completed && mode !== "regenerate") {
        extractMemoriesAfterReply(
            completedChatId,
            String(message || "").trim(),
            completedModel,
            assistantMessage,
        );
    }
}

async function regenerateReply(targetMessage) {
    if (activeRequest || !currentChatId) return;
    stopSpeechPlayback();
    document.querySelector(".welcome").style.display = "none";
    document.querySelector(".main").classList.add("chat-active");
    await runChatStream({
        message: "",
        mode: "regenerate",
        targetMessage,
    });
}

function stopCurrentGeneration(showNotice = true) {
    if (!activeRequest) return;
    activeRequest.showStopNotice = showNotice;
    activeRequest.controller.abort();
}

async function sendMessage() {
    if (activeRequest || isPreparingMessage || voiceBusy || voiceRecorder?.state === "recording") return;
    if (attachmentSelectionError) return;
    const typedMessage = messageInput.value.trim();
    if (!typedMessage && pendingFiles.length === 0) return;
    const selectedFiles = [...pendingFiles];
    if (selectedFiles.length && !await confirmLargeFileProcessing(selectedFiles)) return;
    stopSpeechPlayback();
    const message = typedMessage || "Please analyze the attached file(s).";
    isPreparingMessage = true;
    sendBtn.disabled = true;
    sendBtn.textContent = selectedFiles.length ? "Uploading…" : "Preparing…";
    fileInput.disabled = true;
    document.querySelector(".new-chat").disabled = true;
    let uploadedAttachments = [];

    try {
        if (!currentChatId) {
            const chatResponse = await fetch("/chats", { method: "POST" });
            if (!chatResponse.ok) throw new Error("Unable to create a local chat.");
            const chatData = await chatResponse.json();
            currentChatId = chatData.id;
        }

        if (selectedFiles.length) {
            const formData = new FormData();
            selectedFiles.forEach((file) => formData.append("files", file, file.name));
            const uploadResponse = await fetch(`/chats/${currentChatId}/attachments`, {
                method: "POST",
                body: formData,
            });
            if (!uploadResponse.ok) {
                let detail = "assistant couldn't save those files locally.";
                try {
                    detail = (await uploadResponse.json()).detail || detail;
                } catch {
                    // Keep the friendly local error if the server returned no JSON.
                }
                throw new Error(detail);
            }
            uploadedAttachments = (await uploadResponse.json()).attachments;
            pendingFiles = [];
            attachmentSelectionError = "";
            renderAttachmentPreview();
            await processUploadedAttachments(currentChatId, uploadedAttachments);
        }

        addMessage(message, "user", { attachments: uploadedAttachments });
        removeRegenerateActions();
        document.querySelector(".welcome").style.display = "none";
        document.querySelector(".main").classList.add("chat-active");
        messageInput.value = "";
        isPreparingMessage = false;
        sendBtn.disabled = false;
        document.querySelector(".new-chat").disabled = false;
        await runChatStream({
            message,
            mode: "new",
            attachments: uploadedAttachments.map((attachment) => attachment.id),
        });
    } catch (error) {
        if (selectedFiles.length) {
            pendingFiles = selectedFiles;
            renderAttachmentPreview();
        }
        if (error.name === "AbortError") {
            attachmentStatus.textContent = "Local file reading cancelled. Select Send to try again.";
            attachmentStatus.dataset.state = "setup";
            return;
        }
        const notice = document.createElement("div");
        notice.className = "message assistant message-notice";
        notice.textContent = error.message || "Unable to start a local chat.";
        messages.appendChild(notice);
        messages.scrollTop = messages.scrollHeight;
        console.error(error);
    } finally {
        isPreparingMessage = false;
        fileInput.disabled = false;
        document.querySelector(".new-chat").disabled = false;
        if (!activeRequest) resetSendControls();
    }
}

sendBtn.addEventListener("click", () => {
    if (processingController) {
        if (processingRequestId && processingChatId) {
            void fetch(`/chats/${processingChatId}/attachments/cancel`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ request_id: processingRequestId }),
            }).catch(() => {});
        }
        processingController.abort();
    }
    else if (activeRequest) stopCurrentGeneration(true);
    else sendMessage();
});

document.querySelectorAll(".welcome-prompts [data-prefill]").forEach((button) => {
    button.addEventListener("click", () => {
        messageInput.value = button.dataset.prefill || "";
        messageInput.focus();
    });
});

messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (activeRequest) stopCurrentGeneration(true);
        else sendMessage();
    }
});

async function loadChats() {
    const response = await fetch("/chats");
    allChats = await response.json();
    renderChatLists();
}

function renderChatLists() {
    const chatList = document.getElementById("chatList");
    const pinnedChatList = document.getElementById("pinnedChatList");
    const pinnedSection = document.getElementById("pinnedSection");
    const query = document.getElementById("chatSearch").value.trim().toLowerCase();
    const chats = allChats.filter((chat) => chat.title.toLowerCase().includes(query));
    const pinnedChats = chats.filter((chat) => chat.pinned);
    const recentChats = chats.filter((chat) => !chat.pinned);

    chatList.replaceChildren();
    pinnedChatList.replaceChildren();
    pinnedSection.hidden = pinnedChats.length === 0;

    pinnedChats.forEach((chat) => pinnedChatList.appendChild(createChatRow(chat)));
    recentChats.forEach((chat) => chatList.appendChild(createChatRow(chat)));
}

function createChatRow(chat, archived = false) {
    const wrapper = document.createElement("div");
    wrapper.className = "chat-item-wrapper";

    const chatItem = document.createElement("div");
    chatItem.className = "chat-item";
    chatItem.textContent = chat.title;
    chatItem.dataset.chatId = chat.id;
    chatItem.addEventListener("click", () => openChat(chat.id));

    const menuBtn = document.createElement("button");
    menuBtn.className = "chat-menu-btn";
    menuBtn.textContent = "⋯";
    menuBtn.title = "Chat options";
    menuBtn.setAttribute("aria-label", `Options for ${chat.title}`);
    menuBtn.addEventListener("click", (event) => {
        event.stopPropagation();
        if (archived) toggleArchivedChatMenu(wrapper, chat);
        else toggleChatMenu(wrapper, chat);
    });

    wrapper.append(chatItem, menuBtn);
    return wrapper;
}

function toggleChatMenu(wrapper, chat) {
    document.querySelectorAll(".chat-dropdown").forEach((menu) => menu.remove());
    const dropdown = document.createElement("div");
    dropdown.className = "chat-dropdown";

    const pinButton = document.createElement("button");
    pinButton.textContent = chat.pinned ? "Unpin" : "Pin";
    pinButton.onclick = () => updateChatAction(chat.id, "pin");

    const renameButton = document.createElement("button");
    renameButton.textContent = "Rename";
    renameButton.onclick = () => updateChatAction(chat.id, "rename");

    const archiveButton = document.createElement("button");
    archiveButton.textContent = "Archive";
    archiveButton.onclick = () => updateChatAction(chat.id, "archive");

    const deleteButton = document.createElement("button");
    deleteButton.textContent = "Delete";
    deleteButton.className = "delete-option";
    deleteButton.onclick = () => updateChatAction(chat.id, "delete");

    dropdown.append(pinButton, renameButton, archiveButton, deleteButton);
    wrapper.appendChild(dropdown);
}

function toggleArchivedChatMenu(wrapper, chat) {
    document.querySelectorAll(".chat-dropdown").forEach((menu) => menu.remove());
    const dropdown = document.createElement("div");
    dropdown.className = "chat-dropdown";

    const unarchiveButton = document.createElement("button");
    unarchiveButton.textContent = "Unarchive";
    unarchiveButton.onclick = () => updateChatAction(chat.id, "unarchive");

    const deleteButton = document.createElement("button");
    deleteButton.textContent = "Delete";
    deleteButton.className = "delete-option";
    deleteButton.onclick = () => updateChatAction(chat.id, "delete");

    dropdown.append(unarchiveButton, deleteButton);
    wrapper.appendChild(dropdown);
}

async function updateChatAction(chatId, action) {
    if (action === "rename") {
        const newTitle = prompt("Enter new chat name:");
        if (!newTitle || !newTitle.trim()) return;
        const response = await fetch("/chat-action", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ chat_id: chatId, action: "rename", title: newTitle.trim() }),
        });
        if (response.ok) loadChats();
        return;
    }

    if (action === "delete" && !confirm("Delete this chat permanently?")) return;
    if (String(currentChatId) === String(chatId) && ["delete", "archive"].includes(action)) {
        stopCurrentGeneration(false);
    }

    const response = await fetch("/chat-action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ chat_id: chatId, action }),
    });

    if (response.ok) {
        if (String(currentChatId) === String(chatId) && ["delete", "archive"].includes(action)) {
            currentChatId = null;
            messages.replaceChildren();
            document.querySelector(".main").classList.remove("chat-active");
            document.querySelector(".welcome").style.display = "";
        }
        loadChats();
        const archivedList = document.getElementById("archivedChatList");
        if (archivedList.style.display !== "none") loadArchivedChats();
    }
}

async function openChat(chatId) {
    chatLoadStatus.hidden = true;
    await openChatSafely(chatId, chatLoadGate, {
        onError: (error) => {
            chatLoadStatus.textContent = error.message || "Unable to open this local chat.";
            chatLoadStatus.hidden = false;
        },
        onLoaded: (chatMessages) => {
            if (activeRequest) stopCurrentGeneration(false);
            stopSpeechPlayback();
            currentChatId = chatId;
            messages.replaceChildren();
            document.querySelector(".welcome").style.display = "none";
            document.querySelector(".main").classList.add("chat-active");
            let latestAssistantIndex = -1;
            chatMessages.forEach((message, index) => {
                if (message.role === "assistant") latestAssistantIndex = index;
            });
            chatMessages.forEach((message, index) => {
                addMessage(message.content, message.role, {
                    allowRegenerate: index === latestAssistantIndex,
                    attachments: message.attachments || [],
                });
            });
            renderPendingSensitiveMemories(chatId);
        },
    });
}

function startNewChat() {
    chatLoadGate.begin();
    chatLoadStatus.hidden = true;
    if (activeRequest) stopCurrentGeneration(false);
    if (isPreparingMessage) return;
    stopSpeechPlayback();
    currentChatId = null;
    messages.replaceChildren();
    document.querySelector(".main").classList.remove("chat-active");
    document.querySelector(".welcome").style.display = "";
    messageInput.value = "";
    pendingFiles = [];
    attachmentSelectionError = "";
    renderAttachmentPreview();
    messageInput.focus();
}

document.querySelector(".new-chat").onclick = startNewChat;

document.getElementById("searchChatsBtn").addEventListener("click", function () {
    const searchWrap = document.getElementById("chatSearchWrap");
    const searchInput = document.getElementById("chatSearch");
    const opening = searchWrap.hidden;
    searchWrap.hidden = !opening;
    this.setAttribute("aria-expanded", String(opening));
    if (opening) searchInput.focus();
    else {
        searchInput.value = "";
        renderChatLists();
    }
});

document.getElementById("chatSearch").addEventListener("input", renderChatLists);

async function loadArchivedChats() {
    const archivedList = document.getElementById("archivedChatList");
    const response = await fetch("/archived");
    const chats = await response.json();
    archivedList.replaceChildren();
    chats.forEach((chat) => archivedList.appendChild(createChatRow(chat, true)));
}

document.getElementById("archiveToggle").addEventListener("click", async function () {
    const archivedList = document.getElementById("archivedChatList");
    if (archivedList.style.display === "none") {
        archivedList.style.display = "block";
        this.setAttribute("aria-expanded", "true");
        await loadArchivedChats();
    } else {
        archivedList.style.display = "none";
        this.setAttribute("aria-expanded", "false");
    }
});

loadChats().catch((error) => console.error("Unable to load local chat history", error));
loadModelInfo();
loadAttachmentStatus();
loadSpeechStatus();
loadVoicePreferences().catch((error) => console.error("Unable to load local voice preferences", error));
restoreVoiceMode();
setInterval(() => {
    if (!activeRequest) loadModelInfo();
}, 10000);
