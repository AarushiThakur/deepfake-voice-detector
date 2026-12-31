# Deepfake Voice Detector (ASVspoof 2019 Logical Access)

A from-scratch deep learning audio anti-spoofing classifier built in PyTorch to distinguish genuine human speech (`bonafide`) from synthetic text-to-speech (TTS) and voice conversion (VC) audio (`spoof`), complete with a FastAPI web UI.
## Web UI Demo
![Deepfake Voice Detector Web UI](demo-ui.jpg.png)
## Dataset & Citation
Trained and evaluated on **ASVspoof 2019 Logical Access (LA)** (16 kHz lossless FLAC):
- **Train:** 25,380 clips (2,580 bonafide, 22,800 spoof — attacks `A01`–`A06`)
- **Dev:** 24,844 clips (2,548 bonafide, 22,296 spoof — attacks `A01`–`A06`)
- **Eval:** 71,237 clips (7,355 bonafide, 63,882 spoof — unseen attacks `A07`–`A19`)

> Junichi Yamagishi, Massimiliano Todisco, Md Sahidullah, Héctor Delgado, Xin Wang, Nicolas Evans, Tomi Kinnunen, Kong Aik Lee, Ville Vestman, Andreas Nautsch. (2019). *ASVspoof 2019: Automatic Speaker Verification Spoofing and Countermeasures Challenge Evaluation Kit*. University of Edinburgh, The Centre for Speech Technology Research (CSTR). https://doi.org/10.7488/ds/2555

## Method
- **Features:** 4.0s standardized audio (repeat-pad short, center-crop long) → 80-band log-Mel spectrogram (`80 × 401`), normalized strictly with train-only stats (`mean = -5.363329`, `std = 4.912480`).
- **Model:** Compact 4-block 2D CNN built from scratch (`388,577` parameters), trained with class-weighted `BCEWithLogitsLoss` (`pos_weight = 0.1132`) and early stopping on Dev EER.
- **Shortcut Sanity Check:** Duration-only EER is `48.88%` (train), `48.16%` (dev), and `41.96%` (eval) vs. `50.00%` random chance.

## Results (at Dev-Calibrated Threshold `0.340073`)

- **Dev (Known Attacks `A01`–`A06`):** **0.04% EER** *(used for early stopping and selecting the `0.340073` threshold)*
- **Eval (Unseen Attacks `A07`–`A19` @ `0.340073`):** **6.38% EER** | **72.33%** Accuracy | **100.00%** Precision | **69.15%** Spoof Recall

- **Strongest Unseen Attacks:** `A09` (0.00% EER), `A16` (0.03%), `A14` & `A18` (0.04%), `A19` (0.10%), `A07` (0.12%), `A08` (0.16%).
- **Hardest Unseen Attack:** `A17` (31.99% EER, waveform-filtering voice conversion).

## Limitations
- Trained on studio-clean read English speech (VCTK); performance may degrade under heavy background noise, room reverberation, or telephony/codec compression.
- Magnitude-only log-Mel spectrograms discard phase cues, reducing sensitivity to certain waveform-filtering VC artifacts (`A17`).

## Run Locally
```bash
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
