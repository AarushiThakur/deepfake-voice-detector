(() => {
  "use strict";

  // ─── DOM References ───────────────────────────────────────────────────────
  const statusPill = document.getElementById("status-pill");
  const statusText = document.getElementById("status-text");
  const weightsWarning = document.getElementById("weights-warning");
  const weightsWarningDetail = document.getElementById("weights-warning-detail");

  const tabUpload = document.getElementById("tab-upload");
  const tabRecord = document.getElementById("tab-record");
  const paneUpload = document.getElementById("pane-upload");
  const paneRecord = document.getElementById("pane-record");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");

  const waveformCanvas = document.getElementById("waveform-canvas");
  const recDot = document.getElementById("rec-dot");
  const recLabel = document.getElementById("rec-label");
  const recTimer = document.getElementById("rec-timer");
  const btnRecord = document.getElementById("btn-record");
  const btnStop = document.getElementById("btn-stop");

  const previewBar = document.getElementById("preview-bar");
  const clipName = document.getElementById("clip-name");
  const clipMeta = document.getElementById("clip-meta");
  const audioPlayer = document.getElementById("audio-player");
  const btnClear = document.getElementById("btn-clear");
  const btnAnalyze = document.getElementById("btn-analyze");
  const btnAnalyzeLabel = document.getElementById("btn-analyze-label");

  const errorBanner = document.getElementById("error-banner");
  const errorText = document.getElementById("error-text");

  const resultCard = document.getElementById("result-card");
  const verdictBadge = document.getElementById("verdict-badge");
  const verdictIcon = document.getElementById("verdict-icon");
  const verdictText = document.getElementById("verdict-text");
  const spoofPct = document.getElementById("spoof-pct");
  const bonafideSub = document.getElementById("bonafide-sub");

  const meterTrack = document.getElementById("meter-track");
  const meterFill = document.getElementById("meter-fill");
  const meterZoneSafe = document.querySelector(".meter-zone-safe");
  const meterZoneRisk = document.querySelector(".meter-zone-risk");
  const thresholdMarker = document.getElementById("threshold-marker");
  const thresholdTag = document.getElementById("threshold-tag");
  const thresholdCaption = document.getElementById("threshold-caption");

  const spectrogramImg = document.getElementById("spectrogram-img");
  const metaDuration = document.getElementById("meta-duration");
  const metaSr = document.getElementById("meta-sr");
  const metaChannels = document.getElementById("meta-channels");
  const metaAlign = document.getElementById("meta-align");
  const metaLatency = document.getElementById("meta-latency");
  const metaDevice = document.getElementById("meta-device");

  const benchParams = document.getElementById("bench-params");
  const benchDevEer = document.getElementById("bench-dev-eer");

  // ─── App State ────────────────────────────────────────────────────────────
  let selectedFile = null;
  let objectUrl = null;
  let modelLoaded = false;
  let decisionThreshold = 0.340073;

  // Recorder state
  let audioCtx = null;
  let micStream = null;
  let sourceNode = null;
  let processorNode = null;
  let analyserNode = null;
  let pcmChunks = [];
  let isRecording = false;
  let recordStartTs = 0;
  let timerInterval = null;
  let animFrameId = null;

  const SHIELD_CHECK_SVG = `
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
      <path d="M9 12l2 2 4-4"/>
    </svg>`;

  const ALERT_TRIANGLE_SVG = `
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
      <line x1="12" y1="9" x2="12" y2="13"/>
      <line x1="12" y1="17" x2="12.01" y2="17"/>
    </svg>`;

  // ─── Helpers ──────────────────────────────────────────────────────────────
  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showError(msg) {
    errorText.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorText.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function applyThresholdUI(threshold) {
    decisionThreshold = threshold;
    const pct = threshold * 100;
    const pctLabel = `${pct.toFixed(2)}%`;
    thresholdMarker.style.left = `${pct}%`;
    thresholdTag.textContent = pctLabel;
    thresholdCaption.textContent = `Decision Threshold: ${pctLabel}`;
    if (meterZoneSafe) meterZoneSafe.style.width = `${pct}%`;
    if (meterZoneRisk) meterZoneRisk.style.left = `${pct}%`;
  }

  function setActiveClip(file, subtitleText) {
    clearError();
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    selectedFile = file;
    objectUrl = URL.createObjectURL(file);

    clipName.textContent = file.name;
    clipMeta.textContent = subtitleText || formatBytes(file.size);
    audioPlayer.src = objectUrl;
    previewBar.classList.remove("hidden");
    resultCard.classList.add("hidden");
  }

  function clearClip() {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    selectedFile = null;
    fileInput.value = "";
    audioPlayer.pause();
    audioPlayer.removeAttribute("src");
    audioPlayer.load();
    previewBar.classList.add("hidden");
    resultCard.classList.add("hidden");
    clearError();
  }

  // ─── Status Check ─────────────────────────────────────────────────────────
  async function loadServerStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      modelLoaded = Boolean(data.model_loaded);
      applyThresholdUI(Number(data.threshold ?? 0.340073));

      if (data.param_count) {
        benchParams.textContent = Number(data.param_count).toLocaleString("en-US");
      }
      if (typeof data.best_dev_eer === "number") {
        benchDevEer.textContent = `${(data.best_dev_eer * 100).toFixed(2)}%`;
      }

      if (modelLoaded) {
        statusPill.className = "status-pill status-ready";
        statusText.textContent = `MODEL READY · ${data.device}`;
        weightsWarning.classList.add("hidden");
      } else {
        statusPill.className = "status-pill status-warn";
        statusText.textContent = `WEIGHTS MISSING · ${data.device}`;
        if (data.model_error) {
          weightsWarningDetail.textContent = data.model_error;
        }
        weightsWarning.classList.remove("hidden");
      }
    } catch (err) {
      statusPill.className = "status-pill status-warn";
      statusText.textContent = "SERVER OFFLINE";
      showError(`Unable to reach backend status endpoint: ${err.message}`);
    }
  }

  // ─── Mode Switching ───────────────────────────────────────────────────────
  function switchMode(mode) {
    const isUpload = mode === "upload";
    tabUpload.classList.toggle("active", isUpload);
    tabUpload.setAttribute("aria-selected", String(isUpload));
    tabRecord.classList.toggle("active", !isUpload);
    tabRecord.setAttribute("aria-selected", String(!isUpload));
    paneUpload.classList.toggle("hidden", !isUpload);
    paneRecord.classList.toggle("hidden", isUpload);

    if (isUpload && isRecording) {
      stopRecording();
    }
    if (!isUpload && !isRecording) {
      drawIdleWaveform();
    }
  }

  tabUpload.addEventListener("click", () => switchMode("upload"));
  tabRecord.addEventListener("click", () => switchMode("record"));

  // ─── File Upload / Drag & Drop ────────────────────────────────────────────
  function handleIncomingFile(file) {
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".wav") && !lower.endsWith(".flac")) {
      showError("Unsupported file format. Please choose a .wav or .flac audio file.");
      return;
    }
    setActiveClip(file, `${formatBytes(file.size)} · Ready to analyze`);
  }

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    handleIncomingFile(file);
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    handleIncomingFile(file);
  });

  btnClear.addEventListener("click", clearClip);

  // ─── Microphone Recording -> 16-bit PCM WAV Encoder ───────────────────────
  function drawIdleWaveform() {
    const ctx = waveformCanvas.getContext("2d");
    const { width, height } = waveformCanvas;
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();
  }

  function drawLiveWaveform() {
    if (!isRecording || !analyserNode) return;
    const ctx = waveformCanvas.getContext("2d");
    const { width, height } = waveformCanvas;
    const bufferLength = analyserNode.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    analyserNode.getByteTimeDomainData(dataArray);

    ctx.clearRect(0, 0, width, height);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#38bdf8";
    ctx.beginPath();

    const sliceWidth = width / bufferLength;
    let x = 0;
    for (let i = 0; i < bufferLength; i++) {
      const v = dataArray[i] / 128.0;
      const y = (v * height) / 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      x += sliceWidth;
    }
    ctx.lineTo(width, height / 2);
    ctx.stroke();

    animFrameId = requestAnimationFrame(drawLiveWaveform);
  }

  function encodeWavMono16Bit(float32Chunks, sampleRate) {
    let totalLength = 0;
    for (const chunk of float32Chunks) {
      totalLength += chunk.length;
    }

    const buffer = new ArrayBuffer(44 + totalLength * 2);
    const view = new DataView(buffer);

    const writeString = (offset, str) => {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    };

    // RIFF header
    writeString(0, "RIFF");
    view.setUint32(4, 36 + totalLength * 2, true);
    writeString(8, "WAVE");

    // fmt chunk
    writeString(12, "fmt ");
    view.setUint32(16, 16, true); // PCM chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // Byte rate = SR * channels * bytesPerSample
    view.setUint16(32, 2, true); // Block align
    view.setUint16(34, 16, true); // Bits per sample

    // data chunk
    writeString(36, "data");
    view.setUint32(40, totalLength * 2, true);

    let offset = 44;
    for (const chunk of float32Chunks) {
      for (let i = 0; i < chunk.length; i++) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        offset += 2;
      }
    }

    return new Blob([buffer], { type: "audio/wav" });
  }

  function updateTimer() {
    const elapsed = (performance.now() - recordStartTs) / 1000;
    const mins = Math.floor(elapsed / 60);
    const secs = elapsed % 60;
    recTimer.textContent = `${String(mins).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
  }

  async function startRecording() {
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Microphone access is not available in this browser context. Open http://127.0.0.1:8000 in Chrome, Edge, or Firefox.");
      return;
    }

    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
    } catch (err) {
      showError(`Microphone permission denied or unavailable: ${err.message}`);
      return;
    }

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioContextClass();
    pcmChunks = [];

    sourceNode = audioCtx.createMediaStreamSource(micStream);
    analyserNode = audioCtx.createAnalyser();
    analyserNode.fftSize = 1024;

    // ScriptProcessor captures raw Float32 PCM reliably without HTTPS/Worklet constraints
    processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
    processorNode.onaudioprocess = (event) => {
      if (!isRecording) return;
      const inputData = event.inputBuffer.getChannelData(0);
      pcmChunks.push(new Float32Array(inputData));
    };

    sourceNode.connect(analyserNode);
    analyserNode.connect(processorNode);
    processorNode.connect(audioCtx.destination);

    isRecording = true;
    recordStartTs = performance.now();
    recDot.classList.add("recording");
    recLabel.textContent = "Recording…";
    recTimer.textContent = "00:00.0";
    btnRecord.classList.add("hidden");
    btnStop.classList.remove("hidden");

    timerInterval = setInterval(updateTimer, 100);
    drawLiveWaveform();
  }

  function stopRecording() {
    if (!isRecording) return;
    isRecording = false;

    clearInterval(timerInterval);
    timerInterval = null;
    if (animFrameId) {
      cancelAnimationFrame(animFrameId);
      animFrameId = null;
    }

    const capturedRate = audioCtx ? audioCtx.sampleRate : 16000;
    const chunks = pcmChunks.slice();
    pcmChunks = [];

    if (processorNode) {
      processorNode.disconnect();
      processorNode.onaudioprocess = null;
      processorNode = null;
    }
    if (analyserNode) {
      analyserNode.disconnect();
      analyserNode = null;
    }
    if (sourceNode) {
      sourceNode.disconnect();
      sourceNode = null;
    }
    if (micStream) {
      micStream.getTracks().forEach((track) => track.stop());
      micStream = null;
    }
    if (audioCtx) {
      audioCtx.close().catch(() => {});
      audioCtx = null;
    }

    recDot.classList.remove("recording");
    btnStop.classList.add("hidden");
    btnRecord.classList.remove("hidden");
    drawIdleWaveform();

    const totalSamples = chunks.reduce((acc, c) => acc + c.length, 0);
    if (totalSamples < Math.floor(capturedRate * 0.15)) {
      recLabel.textContent = "Ready to record";
      showError("Recording was too short. Please record at least 0.5 seconds of speech.");
      return;
    }

    const wavBlob = encodeWavMono16Bit(chunks, capturedRate);
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    const wavFile = new File([wavBlob], `mic_recording_${stamp}.wav`, { type: "audio/wav" });
    const durationSec = (totalSamples / capturedRate).toFixed(2);

    recLabel.textContent = `Captured ${durationSec}s WAV`;
    setActiveClip(wavFile, `${formatBytes(wavFile.size)} · ${(capturedRate / 1000).toFixed(1)} kHz mono PCM WAV`);
  }

  btnRecord.addEventListener("click", startRecording);
  btnStop.addEventListener("click", stopRecording);
  drawIdleWaveform();

  // ─── Inference Call & Result Rendering ────────────────────────────────────
  function renderResult(data) {
    const isSpoof = data.verdict === "SPOOF";
    const spoofPercent = Math.max(0, Math.min(100, data.spoof_prob * 100));
    const bonafidePercent = Math.max(0, Math.min(100, data.bonafide_prob * 100));

    applyThresholdUI(Number(data.threshold));

    verdictBadge.className = `verdict-badge ${isSpoof ? "is-spoof" : "is-bonafide"}`;
    verdictIcon.innerHTML = isSpoof ? ALERT_TRIANGLE_SVG : SHIELD_CHECK_SVG;
    verdictText.textContent = isSpoof ? "SPOOF — AI DEEPFAKE" : "BONAFIDE — REAL VOICE";

    spoofPct.textContent = `${spoofPercent.toFixed(2)}%`;
    spoofPct.style.color = isSpoof ? "#f87171" : "#34d399";
    bonafideSub.textContent = `Bonafide: ${bonafidePercent.toFixed(2)}%`;

    meterTrack.setAttribute("aria-valuenow", spoofPercent.toFixed(1));
    meterFill.className = `meter-fill ${isSpoof ? "fill-spoof" : "fill-bonafide"}`;
    // Reset then animate width on next frame
    meterFill.style.width = "0%";
    requestAnimationFrame(() => {
      meterFill.style.width = `${spoofPercent.toFixed(2)}%`;
    });

    spectrogramImg.src = data.spectrogram_png;

    const meta = data.metadata || {};
    metaDuration.textContent = `${Number(meta.duration_sec ?? 0).toFixed(2)} s`;
    metaSr.textContent = meta.was_resampled
      ? `${(meta.sample_rate / 1000).toFixed(1)} kHz → 16 kHz`
      : `${(meta.sample_rate / 1000).toFixed(1)} kHz`;
    metaChannels.textContent = meta.channels === 1 ? "Mono (1 ch)" : `${meta.channels} ch → Mono`;
    metaAlign.textContent = meta.length_action || "—";
    metaLatency.textContent = `${Number(data.latency_ms ?? 0).toFixed(1)} ms`;
    metaDevice.textContent = data.device || "CPU";

    resultCard.classList.remove("hidden");
    resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function analyzeClip() {
    if (!selectedFile) return;
    clearError();

    btnAnalyze.disabled = true;
    const origIcon = btnAnalyze.querySelector("svg");
    if (origIcon) origIcon.classList.add("hidden");

    const spinner = document.createElement("span");
    spinner.className = "spinner";
    btnAnalyze.prepend(spinner);
    btnAnalyzeLabel.textContent = "Analyzing Spectrogram…";

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const res = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(payload.detail || `Server returned HTTP ${res.status}`);
      }

      renderResult(payload);
    } catch (err) {
      showError(err.message || "Prediction failed. Please try another audio clip.");
    } finally {
      spinner.remove();
      if (origIcon) origIcon.classList.remove("hidden");
      btnAnalyzeLabel.textContent = "Analyze Voice Clip";
      btnAnalyze.disabled = false;
    }
  }

  btnAnalyze.addEventListener("click", analyzeClip);

  // Initialize
  loadServerStatus();
})();
