# SonarVault Shield — Voice Forensics & Anti-Spoofing Studio

**AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloud%20Run-0ea5e9?style=for-the-badge)](https://sonarvault-shield-61311142447.asia-south1.run.app)

## Overview

SonarVault Shield is a full-stack voice anti-spoofing and audio forensics web application powered by a hybrid **2D CNN + Bi-LSTM** deep learning model (**93% test accuracy** across 875 held-out samples). It detects synthetic/cloned speech from both live 16 kHz microphone captures and uploaded audio files, visualizes acoustic signatures in real time, persists forensic scan history per user, and supports hardware alert webhooks for Raspberry Pi edge deployments.

## Key Features

- **Real-Time Voice Analysis:** Raw 16 kHz mono microphone capture (with WebRTC DSP disabled & anti-aliased `OfflineAudioContext` resampling) and drag-and-drop audio import (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.webm`).
- **Dual-Domain Acoustic Pipeline (`audio_features.js`):**
  - Silence trimming (`top_db=25`), peak normalization, and pre-emphasis (`0.97`).
  - Fixed 3.0s window (`48,000` samples) extracting **20 z-scored MFCCs** + **128 z-scored Log-Mel Spectrograms** stacked into a `(148, 94, 1)` tensor.
- **ONNX Runtime Inference (`server.js`):** Runs the trained `voice_clone_cnn_rnn` 2D CNN + Bi-LSTM model in Node.js with sub-100ms latency.
- **Interactive Visualizations:** Live Waveform, 128-Bin Mel-Spectrogram heatmap, RMS Energy profile, and animated SVG Confidence Gauge.
- **Cloud Persistence & Auth:** Google Sign-In + Firestore Enterprise (`sonarvault-db`) with least-privilege security rules (`firestore.rules`) for Detection History, Evidence Vault, Voiceprint Enrollment, and System Settings.
- **Hardware Alert Bridge:** Optional Raspberry Pi webhook integration for driving GPIO LEDs, buzzer, and I2C OLED displays.

## Tech Stack

- **Frontend:** HTML5, CSS3 (Obsidian Glassmorphism), Vanilla ES Modules, Web Audio API, HTML5 Canvas
- **Backend:** Node.js, Express, ONNX Runtime (`onnxruntime-node`), Firebase Admin SDK
- **ML Model:** TensorFlow/Keras 2D CNN + Bi-LSTM (`voice_clone_cnn_rnn.keras` → `voice_clone_cnn_rnn.onnx`)
- **Database & Auth:** Cloud Firestore Enterprise, Firebase Authentication (Google Sign-In)
- **Hosting:** Google Cloud Run (`asia-south1`)

## Model Benchmark (875 Held-Out Test Clips)

| Metric | Value |
| :--- | :--- |
| **Test Accuracy** | **93%** (811 / 875) |
| **False Rejection Rate (FRR)** | **3.96%** (437 TN, 18 FP) |
| **False Acceptance Rate (FAR)** | **10.95%** (374 TP, 46 FN) |
| **Input Tensor** | `(148, 94, 1)` |

## Local Development

```bash
npm install
npm start
# Open http://localhost:8080
```
