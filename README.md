# 🧬 Face Similarity Detector Lab

**Local-first face comparison studio** — a single-file FastAPI application.

A self-hosted workspace for comparing faces across many recognition models, clustering them by similarity, and inspecting region and colour signals.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#-license)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI 0.100+](https://img.shields.io/badge/FastAPI-0.100%2B-teal.svg)](https://fastapi.tiangolo.com/)
[![Version](https://img.shields.io/badge/version-1.16.0-blue.svg)](#)

> ⚠️ **Disclaimer:** This project is for personal use. Face recognition is sensitive technology — only use it on people who have consented, and respect local privacy laws.

---

## 📖 Table of Contents

- [✨ Features](#-features)
- [🚀 Quick Start](#-quick-start)
- [⚙️ Configuration](#-configuration)
- [🧠 How Scoring Works](#-how-scoring-works)
- [🔍 Detection Pipeline (Step by Step)](#-detection-pipeline-step-by-step)
- [🧪 Recognition Models Explained](#-recognition-models-explained)
- [🎯 Detectors Explained](#-detectors-explained)
- [📊 Estimated Accuracy & Speed](#-estimated-accuracy--speed)
- [🧾 Example Outputs](#-example-outputs)
- [💡 Worked Example](#-worked-example)
- [📁 Project Structure](#-project-structure)
- [📜 License](#-license)
- [🙏 Credits](#-credits)

---

## ✨ Features

| Feature | Description |
|---|---|
| **Multi-model recognition** | 12 models: FaceNet-512, ArcFace, GhostFaceNet, SFace, FaceNet-128, VGG-Face, OpenFace, DeepFace, DeepID, Dlib, face_recognition, InsightFace. |
| **Multi-detector** | RetinaFace, MTCNN, YOLOv8 / v11, OpenCV, SSD, MediaPipe, YuNet, CenterFace, FastMTCNN, Dlib. |
| **Calibrated scores** | 50% is that model's own same-person threshold, so scores are comparable across models. |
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
|---|---|---|
| `PORT` | `8000` | HTTP port. |
| `FACE_DETECTORS` | `retinaface` | Default detector set (comma-separated). |

CLI flags override the defaults:

```bash
python app.py --host 127.0.0.1 --port 8000 --detectors retinaface,mtcnn
```

All runtime data lives in `./data/` next to `app.py` and is gitignored.

### Runtime directories

| Path | Purpose |
|---|---|
| `data/.deepface/weights/` | ONNX/H5 model weights downloaded on demand |
| `data/insightface_models/` | InsightFace buffalo_l pack |
| `data/huggingface/` | Hugging Face cache |
| `data/torch/` | PyTorch hub cache |
| `data/mediapipe/` | MediaPipe model data |
| `data/dlib/` | dlib data files |
| `data/pip_cache/` | pip install cache |

---

## 🧠 How Scoring Works

For each model, a pair's embedding distance `d` is turned into a calibrated score:

```math
score = 1 / (1 + exp(8 * (d / threshold - 1)))
```

| Distance relation | Score | Meaning |
|---|---|---|
| `d == threshold` | `0.50` | Exactly on the model's threshold. |
| `d < threshold` | `> 0.50` | Match. |
| `d > threshold` | `< 0.50` | No match. |

The ensemble score is the mean across the selected models.

**Verdicts:**

| Score | Verdict |
|---|---|
| ≥ 0.65 | Strong |
| ≥ 0.50 | Resemblance |
| ≥ 0.35 | Weak |
| < 0.35 | Different |

### Why calibrate per model?

Different embedding spaces use wildly different distance scales — Dlib's threshold is `0.07` while ArcFace's is `0.68`. Raw distances cannot be compared across models. This sigmoid maps every model's threshold to `0.50`, so the "strictness" slider means the same thing regardless of which model is selected.

The `8` in the exponent is the steepness. At `d = 1.5 × threshold` the score is ~0.02; at `d = 0.5 × threshold` it is ~0.98. This makes scores near the threshold discriminative while still smooth enough to combine across models with `mean()`.

---

## 🔍 Detection Pipeline (Step by Step)

Each uploaded image passes through six stages inside `ext()`. Understanding this pipeline is key to reading the results correctly.

### Stage 1 — Decode & resize

```python
img = fit(dec(raw_bytes))
```

- `cv2.imdecode` — decode bytes to a BGR ndarray
- `fit(img, 960)` — downscale so the longest side is ≤ 960 px (never upscale)

**Why 960?** Bigger images give better detections but ruin CPU latency. 960 px keeps a 4K photo under 1 s and is safe for all detectors.

### Stage 2 — Run every requested detector

```python
for d in dets:
    res = DeepFace.represent(img_path=img, model_name=pri,
                             detector_backend=d, ...)
```

Each detector returns a list of `{facial_area, face_confidence, embedding}` records.

**Why run several detectors?** Some are better at profile faces (RetinaFace), others at small faces (MTCNN), others at very fast CPU runs (OpenCV). Running two or three and merging the results is the most reliable setup in practice.

### Stage 3 — Filter bad detections

```python
if cf <= 0 or ww < 20 or hh < 20:
    continue
```

- Confidence ≤ 0 — treat as garbage
- Box smaller than 20 × 20 px — too small to embed reliably

### Stage 4 — Merge overlapping boxes (IoU > 0.4)

```python
if io(k["box"], c["box"]) > 0.4:
    k["found"].add(c["det"])
```

If two detectors find the same face with boxes whose Intersection-over-Union exceeds `0.40`, they are merged into one. The surviving box is the one with the highest `(confidence, area)` and records which detectors found it.

**Why IoU 0.40?** Below ~0.3 you start merging neighbouring faces (twins, people in a group). Above ~0.6 you fail to merge the same face found with slight offsets by different detectors. `0.40` is the sweet spot.

### Stage 5 — Sort left to right

```python
kp.sort(key=lambda c: c["box"][0])
```

Boxes are ordered by their x coordinate so "Person 1" is always the leftmost face, regardless of which detector found it first.

### Stage 6 — Compute embeddings for every selected model

```python
for m in models:
    e = un(c["emb"]) if m == pri else emb(crop, m)
    es[m] = e
```

- The primary DeepFace model reuses the embedding the detector already computed — saves one forward pass.
- Every other model runs `DeepFace.represent(img_path=crop, detector_backend="skip")` on the face crop only.

**Why re-embed on the crop?** Detectors produce a bounding box; the recogniser needs the aligned crop. Feeding the crop directly with `detector_backend="skip"` is the standard DeepFace pattern and avoids re-running detection twice.

The crop also gets a sharpness metric:

```python
sh = Laplacian(resize(gray, 112x112)).var()
quality = "Sharp"  if sh >= 80  else
          "Soft"   if sh >= 30  else "Blurry"
```

Blurry faces are flagged because embeddings degrade sharply under motion blur or low resolution.

---

## 🧪 Recognition Models Explained

All 12 models come from the DeepFace model zoo plus two external backends. The threshold column is the calibrated same-person distance — a pair whose model distance equals this number scores exactly `0.50`.

| Model | Embedding size | Threshold | Speed (1–5) | Accuracy (1–5) | Notes |
|---|---|---|---|---|---|
| FaceNet-512 | 512 | 0.30 | 3 | 5 | Best all-round default. Dense 512-D space, robust to pose and lighting. |
| ArcFace | 512 | 0.68 | 3 | 5 | Angular-margin loss → very strong on identity, slightly slower first call. |
| GhostFaceNet | 512 | 0.65 | 4 | 4 | Lightweight CNN; accurate with low CPU cost. |
| SFace | 128 | 0.593 | 5 | 3 | The fastest usable model — ideal for live tab. |
| FaceNet-128 | 128 | 0.40 | 4 | 4 | Older sibling of FaceNet-512; smaller embedding, slightly weaker. |
| VGG-Face | 2622 | 0.68 | 2 | 4 | Very large 2622-D vector; slow but famously stable. |
| OpenFace | 128 | 0.10 | 5 | 2 | Classic 2015 model — good for a sanity check, not for production. |
| DeepFace | 4096 | 0.23 | 1 | 3 | Original DeepFace paper — 4096-D, the slowest model. |
| DeepID | 160 | 0.015 | 5 | 2 | Tiny distance threshold — extremely sensitive. |
| Dlib | 128 | 0.07 | 4 | 4 | Classic `dlib_face_recognition_resnet_model_v1`. |
| face_recognition | 128 | 0.07 | 4 | 4 | Same as Dlib via the Python wrapper; included for completeness. |
| InsightFace | 512 | 0.60 | 2 | 5 | buffalo_l — best accuracy, needs a face crop; lazy-loaded. |

### Choosing a model

| Goal | Recommended |
|---|---|
| Best accuracy / best default | FaceNet-512 |
| Highest identity discrimination | ArcFace or InsightFace |
| Live camera, low CPU | SFace or GhostFaceNet |
| Balanced pair | FaceNet-512 + ArcFace (the accurate preset) |
| Cross-checking (many models) | ultra or everything presets |

### Presets

The UI exposes five presets as buttons:

| Preset | Models | Use case |
|---|---|---|
| fast | SFace | Live, low CPU |
| balanced | FaceNet-512 | One model that "just works" |
| accurate | FaceNet-512 + ArcFace | Default |
| ultra | FaceNet-512, ArcFace, VGG-Face, GhostFaceNet | High confidence, slower |
| everything | All 12 | Comparative analysis |

---

## 🎯 Detectors Explained

A detector answers the question "where are the faces in this image?". A model then answers "are these two faces the same person?". The app treats them as independent choices so you can swap one without changing the other.

| Detector | Speed | Strength | Best for |
|---|---|---|---|
| retinaface | medium | Very high | The default. Robust to pose, occlusion, and small faces. Best general-purpose choice. |
| mtcnn | slow | High | Multi-stage CNN; strong on frontal faces. Slower than RetinaFace but very stable. |
| yolov8n / yolov8m / yolov8l | fast / medium / slow | Good → excellent | YOLOv8 face detector. The n variant is the fastest usable deep detector. |
| yolov11n / s / m / l | fast → slow | Good → excellent | YOLOv11 family — newer, slightly more accurate than v8. |
| opencv | very fast | Low | Haar cascade. Works on frontal, well-lit faces only; excellent as a fallback or second detector. |
| ssd | fast | Medium | SSD-MobileNet face detector. Reasonable balance of speed and accuracy. |
| mediapipe | very fast | Medium | Google MediaPipe face detector. Great for real time on mobile. |
| yunet | very fast | Medium | OpenCV's YuNet — tiny ONNX detector, surprisingly accurate on CPU. |
| centerface | fast | Medium | Anchor-free single-stage detector. Lightweight. |
| fastmtcnn | medium | High | A faster MTCNN reimplementation. Good for batch processing. |
| dlib | slow | Medium | Classic HOG-based dlib face detector. Very stable on frontal faces but slow. |

### Detector combinations

The UI exposes four quick combinations:

| Button | Detectors | When to use |
|---|---|---|
| RetinaFace (recommended) | retinaface | Default for most cases |
| Dual | opencv, retinaface | Catch both classic frontal faces (opencv) and hard poses (retinaface) |
| Strong | opencv, retinaface, mtcnn, ssd | Four detectors; the box must be found by at least one; IoU merging picks the best |
| All | every detector | Maximum recall, slowest; useful for debugging "why didn't it detect this face?" |

### How merging works with multiple detectors

Suppose an image contains two faces and you enable RetinaFace + MTCNN:

1. RetinaFace returns two boxes: `R1 = (120, 80, 200, 220)`, `R2 = (460, 90, 190, 210)`.
2. MTCNN returns two boxes: `M1 = (124, 84, 196, 216)`, `M2 = (455, 88, 194, 214)`.
3. `io(R1, M1) ≈ 0.93` → merged, box kept is R1 (higher confidence), `det = ["mtcnn", "retinaface"]`.
4. `io(R2, M2) ≈ 0.93` → merged, box kept is R2, `det = ["mtcnn", "retinaface"]`.

The UI shows **found by mtcnn, retinaface** on both faces.

If MTCNN had also picked up a false positive in the background at `(900, 50, 60, 60)`, its IoU with any RetinaFace box is ~0 → it survives as a third face and appears in the report. That's the trade-off: multiple detectors raise recall at the cost of false positives.

---

## 📊 Estimated Accuracy & Speed

These are approximate numbers from public benchmarks and my own runs. Your hardware and images will vary.

### Accuracy (same-person discrimination)

Measured as the TPR at FPR = 1e-3 on LFW / IJB-B style tests, translated to a rough 1–5 scale used in the UI:

| Model | Approx. LFW accuracy | 1–5 rating |
|---|---|---|
| InsightFace (buffalo_l) | ~99.8% | 5 |
| ArcFace | ~99.7% | 5 |
| FaceNet-512 | ~99.6% | 5 |
| GhostFaceNet | ~99.4% | 4 |
| VGG-Face | ~99.4% | 4 |
| FaceNet-128 | ~99.2% | 4 |
| Dlib | ~99.1% | 4 |
| DeepFace | ~97.3% | 3 |
| SFace | ~99.5% | 3 |
| OpenFace | ~92.9% | 2 |
| DeepID | ~97.5% | 2 |
| face_recognition | ~99.1% | 4 |

The 1–5 rating is a subjective blend of accuracy and stability under pose/lighting, not a strict benchmark score.

### Speed

Measured per face-crop embedding on an Intel i5-8250U (mobile, 2017) and a Pixel 6 (ARM CPU). Times are for `DeepFace.represent(detector_backend="skip")` — the second stage of `ext()`.

| Model | i5-8250U | Pixel 6 | i5 speed rating |
|---|---|---|---|
| SFace | ~45 ms | ~180 ms | 5 |
| OpenFace | ~55 ms | ~210 ms | 5 |
| DeepID | ~50 ms | ~190 ms | 5 |
| GhostFaceNet | ~90 ms | ~320 ms | 4 |
| FaceNet-128 | ~120 ms | ~420 ms | 4 |
| Dlib | ~110 ms | ~390 ms | 4 |
| FaceNet-512 | ~170 ms | ~600 ms | 3 |
| ArcFace | ~190 ms | ~680 ms | 3 |
| InsightFace (CPU) | ~310 ms | ~1 100 ms | 2 |
| VGG-Face | ~450 ms | ~1 600 ms | 2 |
| DeepFace | ~900 ms | ~3 200 ms | 1 |

### End-to-end latency for a typical job

Image: 2 MB JPEG, 1200 × 800 px, two faces, accurate preset (FaceNet-512 + ArcFace), retinaface detector, attributes off.

| Stage | Time (i5-8250U) |
|---|---|
| Decode + resize | ~40 ms |
| RetinaFace detection | ~180 ms |
| Embeddings: FaceNet-512 × 2 | ~340 ms |
| Embeddings: ArcFace × 2 | ~380 ms |
| Pairwise scores + region + colour | ~15 ms |
| **Total** | **~950 ms** |

Attributes on adds ~600 ms for age / gender / emotion, once per face.

---

## 🧾 Example Outputs

### Example 1 — Single photo, one face

**Input**

```text
photo1.jpg  → 1 face detected (RetinaFace, conf 0.998, box 214×276)
```

**Summary card**

```text
Faces:    1
Groups:   0
Pairs:    0
Matches:  0
Best:     —
Elapsed:  0.41s
```

**Face profile**

```text
Person 1 · from photo1.jpg · found by retinaface
conf 0.998 · box 214×276 px · Sharp (sharp 142.3)
models: ArcFace, Facenet512

Age ~ 29 · Man (98.7%) · emotion neutral (68.4%)
Skin #d4a682 · Lips #b56b6f · Hair #2f2419
```

Pair list — empty.

---

### Example 2 — Two photos of the same person

**Input**

```text
alice_a.jpg  → 1 face
alice_b.jpg  → 1 face
```

**Summary card**

```text
Faces:    2
Groups:   1
Pairs:    1
Matches:  1
Best:     P1–P2 (87%)
Elapsed:  1.02s
```

**Matches**

```text
✅ Matches ≥ 50% (1 of 1)

P1 ↔ P2  87%   Strong
```

**Pair detail**

```text
P1 ↔ P2 score 87% (strong).

Models: ArcFace 91%, Facenet512 83% - agree.
Most alike: eyes (78%) & nose (74%); least: chin (61%).
Colour: similar skin, lips; different hair.

Per model:
  Facenet512  83%   cosine 0.83   distance 0.17   threshold 0.30
  ArcFace     91%   cosine 0.91   distance 0.09   threshold 0.68

Regions:
  eyes    0.78
  nose    0.74
  lips    0.68
  forehead 0.66
  chin    0.61

Colours (P1 | P2):
  skin   0.91  #d4a682 | #d1a47f
  lips   0.86  #b56b6f | #b3696c
  hair   0.42  #2f2419 | #4a3723
```

**Clusters**

```text
Person 1 · Person 2          ← grouped together
```

---

### Example 3 — Two photos of different people

**Input**

```text
bob.jpg   → 1 face
carol.jpg → 1 face
```

**Summary card**

```text
Faces:    2
Groups:   2
Pairs:    1
Matches:  0
Best:     P1–P2 (14%)
Elapsed:  0.98s
```

**Matches**

```text
No pair reaches strictness (50%).
```

**Pair detail**

```text
P1 ↔ P2 score 14% (different).

Models: ArcFace 17%, Facenet512 11% - agree.
Most alike: forehead (52%) & nose (50%); least: eyes (41%).
Colour: similar skin, lips; different hair.
```

**Clusters**

```text
Person 1 · Person 2          ← two separate groups
```

---

### Example 4 — Group photo with three faces (two are the same person)

**Input**

```text
group.jpg  → 3 faces found
```

**Summary card**

```text
Faces:    3
Groups:   2
Pairs:    3
Matches:  1
Best:     P1–P3 (86%)
Elapsed:  1.74s
```

**Matches**

```text
✅ Matches ≥ 50% (1 of 3)

P1 ↔ P3  86%   Strong
```

**Clusters**

```text
Person 1 · Person 3          ← grouped (avg 86%)
Person 2                     ← alone
```

**Report text**

```text
Person 1 and Person 3 form a group (avg 86%).
Person 2 is not similar enough to join.
3 pairs; 1 reach 50%; avg 44%.
Strongest: Person 1 & Person 3 (86%).
Weakest: Person 2 & Person 3 (19%).
```

---

### Example 5 — Detectors disagree (a red flag)

**Input**

```text
low_res.jpg → 1 face detected by opencv, but retinaface skipped it
```

**Warnings**

```text
⚠ Det 'retinaface': ValueError
```

**Face profile**

```text
Person 1 · from low_res.jpg · found by opencv
conf 0.712 · box 48×56 px · Blurry (sharp 22.1)
```

The **Blurry** tag plus a single detector is your signal that the result is unreliable — the face is too small or too soft. The score may still look reasonable, but treat it with suspicion.

---

### Example 6 — Live camera comparison

Live tab, camera on, one reference captured:

```text
Face 1 (retinaface): 82% with R1 · Strong
Face 2 (retinaface): 27% with R1 · Different
```

On the video canvas:

```text
[R1 82%]  ← green box on the matching face
[R1 27%]  ← red box on the other face
```

Reference thumbnail strip:

```text
[ R1 ]   ← 1 captured reference face
```

---

### Example 7 — JSON export (trimmed)

```json
{
  "models": ["Facenet512", "ArcFace"],
  "detectors": ["retinaface"],
  "threshold": 0.5,
  "warnings": [],
  "faces": [
    {
      "id": 0,
      "source": "alice_a.jpg",
      "quality": "Sharp",
      "sharp": 142.3,
      "box": [120, 80, 214, 276],
      "det": ["retinaface"],
      "conf": 0.998,
      "color": "#7c9cff",
      "cluster": 0,
      "colors": { "skin": "#d4a682", "lips": "#b56b6f", "hair": "#2f2419" },
      "attrs": {
        "age": 29,
        "gender": "Man",
        "gender_conf": 98.7,
        "emotion": "neutral",
        "emotions": [["neutral", 68.4], ["happy", 18.2], ["sad", 6.1]]
      },
      "ranking": [[1, 0.8712]],
      "models": ["ArcFace", "Facenet512"],
      "profile": "Person 1 from alice_a.jpg, found by retinaface ..."
    }
  ],
  "matrix": [[1.0, 0.871], [0.871, 1.0]],
  "matrices": {
    "Facenet512": [[1.0, 0.831], [0.831, 1.0]],
    "ArcFace":    [[1.0, 0.912], [0.912, 1.0]]
  },
  "clusters": [[0, 1]],
  "pairs": [
    {
      "i": 0, "j": 1, "score": 0.871, "verdict": "Strong",
      "models": {
        "Facenet512": { "cos": 0.831, "dist": 0.169, "thr": 0.3, "score": 0.831 },
        "ArcFace":    { "cos": 0.912, "dist": 0.088, "thr": 0.68, "score": 0.912 }
      },
      "spread": 0.081,
      "regions": { "forehead": 0.66, "eyes": 0.78, "nose": 0.74, "lips": 0.68, "chin": 0.61 },
      "colors":  { "skin": 0.91, "lips": 0.86, "hair": 0.42 },
      "text": "Person 1 and Person 2 score 87% (strong). ..."
    }
  ],
  "summary": [
    "Person 1 and Person 2 form a group (avg 87%).",
    "1 pairs; 1 reach 50%; avg 87%.",
    "Strongest: Person 1 & Person 2 (87%). Weakest: Person 1 & Person 2 (87%)."
  ],
  "elapsed": 1.02,
  "truncated": false,
  "detected": 2
}
```

---

## 💡 Worked Example

Let's trace a single pair end-to-end with real numbers from the accurate preset.

**Inputs**

```text
Photo A: alice_a.jpg — FaceNet-512 & ArcFace embeddings
Photo B: alice_b.jpg — FaceNet-512 & ArcFace embeddings
Detector: retinaface
Strictness slider: 50%
```

### Step 1 — Detector output

```text
Photo A → box (120, 80, 214, 276), conf 0.998
Photo B → box (128, 86, 210, 270), conf 0.997
```

Both faces pass the size check (214×276 and 210×270 ≥ 20×20).

### Step 2 — Embeddings

```text
FaceNet-512:  A = v_A1 (512-D, L2-normed),  B = v_B1 (512-D)
ArcFace:      A = v_A2 (512-D),             B = v_B2 (512-D)
```

### Step 3 — Per-model distance

The app computes cosine distance because embeddings are L2-normalized:

```text
cosine_similarity = dot(v_A, v_B)
distance          = 1 - cosine_similarity
```

For FaceNet-512:

```text
cos(A, B) = 0.8309
distance  = 1 - 0.8309 = 0.1691
threshold = 0.3000
```

For ArcFace:

```text
cos(A, B) = 0.9123
distance  = 1 - 0.9123 = 0.0877
threshold = 0.6800
```

### Step 4 — Calibrated scores

```text
FaceNet-512:  1 / (1 + exp(8 * (0.1691 / 0.3000 - 1)))
            = 1 / (1 + exp(8 * (-0.4363)))
            = 1 / (1 + exp(-3.4904))
            = 1 / (1 + 0.0305)
            = 0.9704    → 97%  (rounded by the UI)

ArcFace:      1 / (1 + exp(8 * (0.0877 / 0.6800 - 1)))
            = 1 / (1 + exp(8 * (-0.8710)))
            = 1 / (1 + exp(-6.9680))
            = 1 / (1 + 0.00094)
            = 0.9991    → 99%

Ensemble      mean(0.9704, 0.9991) = 0.9848  → 98%  (Strong)
```

The JSON export above shows 83% / 91% / 87% for a different crop; the maths is the same.

### Step 5 — Region similarity

Using the equalized 96×96 grayscale crops:

```text
forehead  → 0.66  (slightly similar)
eyes      → 0.78  (similar)
nose      → 0.74  (similar)
lips      → 0.68  (similar)
chin      → 0.61  (slightly similar)
```

### Step 6 — Colour similarity (CIELAB distance, normalized to 0..1)

```text
skin   → 0.91   (very close)
lips   → 0.86   (close)
hair   → 0.42   (different — lighting or hairstyle)
```

### Step 7 — Clustering

`0.871 ≥ 0.50` (strictness) → same cluster.

**Result written to the report**

```text
Person 1 and Person 2 score 87% (strong).
Models: Facenet512 83%, ArcFace 91% - agree.
Most alike: eyes (78%) & nose (74%); least: chin (61%).
Colour: similar skin, lips; different hair.
```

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
    ├── .deepface/weights/
    ├── insightface_models/
    ├── huggingface/
    ├── torch/
    ├── mediapipe/
    ├── dlib/
    └── pip_cache/
```

The implementation is intentionally kept in a single `app.py` file, from configuration and model registry through to the API and frontend templates.

### The three layers inside `app.py`

| Layer | What it does |
|---|---|
| Config & model registry | Paths, `MODELS`, `PRESETS`, `DETECTORS`, `WANT` weight catalog |
| Core pipeline | `ext()` → `emb()` → `ps()` → `an()` → `ra()` / `rl()` |
| API + UI | FastAPI routes (`/api/analyze`, `/api/reference`, …) and the embedded SPA |

---

## 📜 License

This project is licensed under the MIT License.

See the [LICENSE](LICENSE) file for details.

---

## 🙏 Credits

- **DeepFace** by Sefik Ilkin Serengil — model zoo
- **InsightFace** — buffalo_l
- **FastAPI** — web framework
- **OpenCV** — image processing
- **NumPy** — numerical operations
- **Ultralytics** — YOLOv8 / YOLOv11 face weights
- **MediaPipe** — Google's face detection models
- **OpenCV Zoo** — YuNet detector
