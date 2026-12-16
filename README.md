# 🧬 Face Similarity Detector Lab

**Local-first face comparison studio — a single-file FastAPI application.**

A self-hosted workspace for comparing faces across many recognition models, clustering them by similarity, and inspecting region and colour signals.

**Version:** `1.16.0`

![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-teal.svg)
![Version](https://img.shields.io/badge/version-1.16.0-blue.svg)

> ⚠️ **Disclaimer:** This project is for personal use. Face recognition is sensitive technology — only use it on people who have consented, and respect local privacy laws.

---

## 📖 Table of Contents

- [📖 Table of Contents](#-table-of-contents)
- [✨ Features](#-features)
- [🚀 Quick Start](#-quick-start)
- [⚙️ Configuration](#-configuration)
- [🧠 How Scoring Works](#-how-scoring-works)
- [📁 Project Structure](#-project-structure)
- [📜 License](#-license)
- [🙏 Credits](#-credits)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Multi-model recognition** | 12 models: FaceNet-512, ArcFace, GhostFaceNet, SFace, FaceNet-128, VGG-Face, OpenFace, DeepFace, DeepID, Dlib, `face_recognition`, InsightFace. |
| **Multi-detector** | RetinaFace, MTCNN, YOLOv8 / v11, OpenCV, SSD, MediaPipe, YuNet, CenterFace, FastMTCNN, Dlib. |
| **Calibrated scores** | `50%` is that model's own same-person threshold, so scores are comparable across models. |
| **Clustering** | Faces are grouped by the calibrated score against a configurable strictness. |
| **Region & colour** | Per-region structural similarity plus skin, lips, and hair colour matching. |
| **Attributes** | Optional age, gender, and emotion estimation. |
| **Live camera** | Real-time comparison against captured reference faces. |
| **IP camera** | RTSP / HTTP camera URL support. |
| **Exports** | JSON, CSV, TXT, and clipboard. |
| **One-click downloads** | Fetches every weight file into `data/.deepface/weights/`. |

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOU/Face-Similarity-Lab.git
cd Face-Similarity-Lab
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
python app.py
```

Open http://127.0.0.1:8000.

Click **📥 Download all** on first run to fetch model weights (~2 GB, one time).

---

## ⚙️ Configuration

The application is configured through environment variables and CLI flags.

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | HTTP port. |
| `FACE_DETECTORS` | `retinaface` | Default detector set (comma-separated). |

CLI flags override the defaults:

```bash
python app.py --host 127.0.0.1 --port 8000 --detectors retinaface,mtcnn
```

All runtime data lives in `./data/` next to `app.py` and is gitignored.

---

## 🧠 How Scoring Works

For each model, a pair's embedding distance `d` is turned into a calibrated score:

```math
score = 1 / (1 + exp(8 * (d / threshold - 1)))
```

| Distance relation | Score | Meaning |
|-------------------|-------|---------|
| `d == threshold` | `0.50` | Exactly on the model's threshold. |
| `d < threshold` | `> 0.50` | Match. |
| `d > threshold` | `< 0.50` | No match. |

The **ensemble score** is the mean across the selected models.

**Verdicts:**

| Score | Verdict |
|-------|---------|
| `≥ 0.65` | Strong |
| `≥ 0.50` | Resemblance |
| `≥ 0.35` | Weak |
| `< 0.35` | Different |

---

## 📁 Project Structure

```text
Face-Similarity-Lab/
├── app.py               # Everything: config, models, API, templates
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
└── data/                # Created on first run (gitignored)
```

The implementation is intentionally kept in a single `app.py` file, from configuration and model registry through to the API and frontend templates.

---

## 📜 License

This project is licensed under the MIT License.

See the `LICENSE` file for details.

---

## 🙏 Credits

- **DeepFace** by Sefik Ilkin Serengil — model zoo
- **InsightFace** — `buffalo_l`
- **FastAPI** — web framework
- **OpenCV** — image processing
- **NumPy** — numerical operations
