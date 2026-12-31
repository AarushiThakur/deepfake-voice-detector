"""
Deepfake Voice Detector — FastAPI Backend
==========================================
Serves a single-page dark-mode audio-forensics UI and runs PyTorch CNN
inference on uploaded or microphone-recorded .wav / .flac audio clips.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# ─── Paths & Constants ────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
WEIGHTS_PATH = BASE_DIR / "best_cnn.pt"
NORM_STATS_PATH = BASE_DIR / "norm_stats.json"
THRESHOLD_PATH = BASE_DIR / "dev_threshold.json"

TARGET_SR = 16_000
TARGET_SAMPLES = 64_000  # 4.0 seconds at 16 kHz
N_FFT = 512
HOP_LENGTH = 160
N_MELS = 80
EXPECTED_FRAMES = 401
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTENSIONS = {".wav", ".flac"}

logger = logging.getLogger("deepfake_voice_detector")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


# ─── Model Architecture (exact match for best_cnn.pt) ─────────────────────────
class DeepfakeCNN(nn.Module):
    """4-block CNN for ASVspoof 2019 LA log-Mel spectrogram classification."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 1 -> 32 + MaxPool2d(2)
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: 32 -> 64 + MaxPool2d(2)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: 64 -> 128 + MaxPool2d(2)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4: 128 -> 256 (no MaxPool)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x).squeeze(1)


# ─── Runtime State ────────────────────────────────────────────────────────────
@dataclass
class AppState:
    device: torch.device
    model: DeepfakeCNN | None = None
    mel_transform: torchaudio.transforms.MelSpectrogram | None = None
    mean: float = -5.363329
    std: float = 4.912480
    threshold: float = 0.340073
    best_dev_eer: float = 0.0004
    param_count: int = 0
    model_loaded: bool = False
    model_error: str | None = None


state = AppState(device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
    return checkpoint


def load_artifacts() -> None:
    """Load normalization stats, threshold config, Mel transform, and CNN weights once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state.device = device

    # Load normalization stats
    try:
        norm_stats = _load_json(NORM_STATS_PATH)
        state.mean = float(norm_stats["mean"])
        state.std = float(norm_stats["std"])
    except Exception as exc:
        logger.warning("Failed to read %s (%s); using configured defaults.", NORM_STATS_PATH.name, exc)

    # Load decision threshold & dev EER
    try:
        thresh_cfg = _load_json(THRESHOLD_PATH)
        state.threshold = float(thresh_cfg["threshold"])
        state.best_dev_eer = float(thresh_cfg["best_dev_eer"])
    except Exception as exc:
        logger.warning("Failed to read %s (%s); using configured defaults.", THRESHOLD_PATH.name, exc)

    # Build MelSpectrogram transform once
    state.mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )

    # Build model & inspect exact parameter count
    model = DeepfakeCNN()
    state.param_count = sum(p.numel() for p in model.parameters())

    if not WEIGHTS_PATH.is_file():
        state.model = None
        state.model_loaded = False
        state.model_error = (
            f"Weights file not found: {WEIGHTS_PATH.name}. "
            "Place best_cnn.pt in the same folder as app.py and restart the server."
        )
        logger.warning(state.model_error)
        return

    try:
        checkpoint = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
        model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
        model.to(device)
        model.eval()
        state.model = model
        state.model_loaded = True
        state.model_error = None
        logger.info(
            "Loaded %s on %s | params=%s | mean=%.6f std=%.6f | threshold=%.6f",
            WEIGHTS_PATH.name,
            device,
            f"{state.param_count:,}",
            state.mean,
            state.std,
            state.threshold,
        )
    except Exception as exc:
        state.model = None
        state.model_loaded = False
        state.model_error = f"Failed to load {WEIGHTS_PATH.name}: {exc}"
        logger.exception("Error loading model weights")


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Deepfake Voice Detector",
    description="Audio forensics CNN inference API trained on ASVspoof 2019 LA.",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Audio Preprocessing & Spectrogram Rendering ──────────────────────────────
def preprocess_audio(raw_bytes: bytes) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Exact preprocessing pipeline:
      1. Decode .wav / .flac with soundfile (no ffmpeg/torchaudio backend issues on Windows)
      2. Convert stereo/multi-channel to mono by averaging channels
      3. Resample to 16,000 Hz via torchaudio.functional.resample if needed
      4. Standardize length to 64,000 samples (repeat-pad if shorter, center-crop if longer)
      5. Compute 80-band log-Mel spectrogram: log(mel + 1e-6)
      6. Normalize with (log_mel - mean) / (std + 1e-8) and reshape to (1, 1, 80, 401)
    """
    try:
        audio_np, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode audio file. Please upload a valid .wav or .flac clip. ({exc})",
        ) from exc

    num_samples, num_channels = audio_np.shape
    if num_samples == 0:
        raise HTTPException(status_code=400, detail="Audio file contains no samples.")

    if not np.isfinite(audio_np).all():
        raise HTTPException(status_code=400, detail="Audio file contains NaN or infinite values.")

    duration_sec = num_samples / float(orig_sr)

    # 1. Convert stereo/multi-channel to mono by averaging channels
    mono_np = np.ascontiguousarray(audio_np.mean(axis=1), dtype=np.float32)
    wav = torch.from_numpy(mono_np)

    # 2. Resample to 16,000 Hz if needed
    was_resampled = orig_sr != TARGET_SR
    if was_resampled:
        wav = torchaudio.functional.resample(wav, orig_freq=orig_sr, new_freq=TARGET_SR)

    # 3. Standardize length to 64,000 samples (4.0 seconds)
    length = wav.shape[0]
    if length == 0:
        raise HTTPException(status_code=400, detail="Audio clip became empty after resampling.")

    if length < TARGET_SAMPLES:
        repeats = (TARGET_SAMPLES // length) + 1
        wav = wav.repeat(repeats)[:TARGET_SAMPLES]
        length_action = "repeat-padded"
    elif length > TARGET_SAMPLES:
        start = (length - TARGET_SAMPLES) // 2
        wav = wav[start : start + TARGET_SAMPLES]
        length_action = "center-cropped"
    else:
        length_action = "exact 4.0s"

    # 4. Compute 80-band log-Mel spectrogram
    assert state.mel_transform is not None
    mel = state.mel_transform(wav)
    log_mel = torch.log(mel + 1e-6)

    if log_mel.shape != (N_MELS, EXPECTED_FRAMES):
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected spectrogram shape {tuple(log_mel.shape)}; expected ({N_MELS}, {EXPECTED_FRAMES}).",
        )

    # 5. Normalize and reshape to (1, 1, 80, 401)
    norm_mel = (log_mel - state.mean) / (state.std + 1e-8)
    model_input = norm_mel.reshape(1, 1, N_MELS, EXPECTED_FRAMES)

    metadata = {
        "sample_rate": int(orig_sr),
        "target_sample_rate": TARGET_SR,
        "channels": int(num_channels),
        "duration_sec": round(duration_sec, 3),
        "original_samples_16k": int(length),
        "was_resampled": was_resampled,
        "length_action": length_action,
        "spectrogram_shape": [N_MELS, EXPECTED_FRAMES],
    }
    return model_input, log_mel, metadata


def render_spectrogram_png_base64(log_mel: torch.Tensor) -> str:
    """Render the 80x401 log-Mel spectrogram as a dark-themed base64 PNG (thread-safe)."""
    spec_np = log_mel.detach().cpu().numpy()

    bg_color = "#080d18"
    fg_color = "#94a3b8"
    grid_color = "#1e293b"

    fig = Figure(figsize=(8.6, 2.75), dpi=160, facecolor=bg_color)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.072, 0.21, 0.825, 0.70])
    ax.set_facecolor(bg_color)

    img = ax.imshow(
        spec_np,
        origin="lower",
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
        extent=[0.0, 4.0, 0, N_MELS],
    )

    ax.set_xlabel("Time (seconds)", color=fg_color, fontsize=8.5, labelpad=6)
    ax.set_ylabel("Mel Band", color=fg_color, fontsize=8.5, labelpad=6)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.tick_params(colors=fg_color, labelsize=7.5, length=3, color=grid_color)

    for spine in ax.spines.values():
        spine.set_edgecolor("#223047")
        spine.set_linewidth(0.8)

    # Compact colorbar on the right
    cax = fig.add_axes([0.912, 0.21, 0.016, 0.70])
    cbar = fig.colorbar(img, cax=cax)
    cbar.outline.set_edgecolor("#223047")
    cbar.outline.set_linewidth(0.8)
    cbar.ax.tick_params(colors=fg_color, labelsize=7, length=2, color=grid_color)
    cbar.set_label("log(Mel)", color=fg_color, fontsize=7.5, labelpad=6)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg_color, dpi=160)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# ─── API Endpoints ────────────────────────────────────────────────────────────
@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    """Return runtime status, loaded configuration, and model benchmarks."""
    return {
        "model_loaded": state.model_loaded,
        "model_error": state.model_error,
        "device": str(state.device).upper(),
        "weights_file": WEIGHTS_PATH.name,
        "norm_stats": {"mean": state.mean, "std": state.std},
        "threshold": state.threshold,
        "best_dev_eer": state.best_dev_eer,
        "param_count": state.param_count,
        "benchmarks": {
            "dataset": "ASVspoof 2019 LA",
            "params": state.param_count,
            "dev_eer": state.best_dev_eer,
            "eval_eer": 0.0638,
            "unseen_attacks": "A07–A19",
        },
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    """Analyze an uploaded .wav or .flac audio clip and return spoof verdict + spectrogram."""
    if not state.model_loaded or state.model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                state.model_error
                or "Model weights (best_cnn.pt) are not loaded. Place best_cnn.pt beside app.py and restart."
            ),
        )

    filename = file.filename or "recording.wav"
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{suffix}'. Please provide a .wav or .flac file.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large. Maximum supported size is 50 MB.")

    t0 = time.perf_counter()
    model_input, log_mel, meta = preprocess_audio(raw_bytes)

    with torch.inference_mode():
        x = model_input.to(state.device)
        spoof_prob = float(torch.sigmoid(state.model(x)).item())

    verdict = "SPOOF" if spoof_prob >= state.threshold else "BONAFIDE"
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    spectrogram_png = render_spectrogram_png_base64(log_mel)

    return JSONResponse(
        {
            "filename": filename,
            "verdict": verdict,
            "spoof_prob": spoof_prob,
            "bonafide_prob": 1.0 - spoof_prob,
            "threshold": state.threshold,
            "device": str(state.device).upper(),
            "latency_ms": latency_ms,
            "metadata": meta,
            "spectrogram_png": spectrogram_png,
        }
    )


# ─── Frontend Static Serving ──────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
