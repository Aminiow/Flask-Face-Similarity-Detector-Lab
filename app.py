#!/usr/bin/env python3
"""
Face Similarity Lab — Local-first face comparison studio - (Version 1.12.0).

A single-file FastAPI application that:

- Extracts faces from one or more uploaded photos (drag/drop/paste)
- Computes embeddings with multiple recognition models (FaceNet-512, ArcFace,
  GhostFaceNet, SFace, VGG-Face, OpenFace, DeepFace, DeepID, Dlib,
  face_recognition, InsightFace)
- Detects faces with a multi-select list of detectors (RetinaFace, MTCNN,
  YOLOv8/v11, OpenCV, SSD, MediaPipe, YuNet, CenterFace, Dlib, FastMTCNN)
- Scores every pair with a **calibrated** match probability (50% = that
  model's own same-person threshold)
- Groups faces into clusters using the calibrated score
- Optionally estimates age / gender / emotion
- Provides a live camera tab with real-time comparison against captured
  reference faces
- Can download every model weight in one click into `data/.deepface/weights/`
  (nothing is bundled with the source)

Everything runs locally. There is no telemetry.

Process model
-------------
Run as a single process:

    python app.py

The app keeps reference embeddings in process memory, so a single worker is
required. The scheduler-style background tasks (weight downloads, pip installs)
are daemon threads started by the API handlers.

License: MIT. Personal use only. Not affiliated with any model vendor.
"""

from __future__ import annotations

import base64
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG — paths & environment
# ═══════════════════════════════════════════════════════════════════════════

# All runtime state lives under ./data next to app.py.
P = Path(__file__).resolve().parent
C = P / "data"
W = C / ".deepface" / "weights"    # DeepFace ONNX/H5 weights
I = C / "insightface_models"        # InsightFace buffalo_l
H = C / "huggingface"               # HF cache
T = C / "torch"                     # torch hub cache
M = C / "mediapipe"                 # mediapipe data
D = C / "dlib"                      # dlib data
PC = C / "pip_cache"                # pip cache

# Create every directory eagerly — the app assumes they exist.
for d in (C, W, I, H, T, M, D, PC):
    d.mkdir(parents=True, exist_ok=True)

# Point every library at our local cache so nothing escapes to $HOME.
os.environ.update({
    "DEEPFACE_HOME": str(C),
    "DEEPFACE_WEIGHTS_DIR": str(W),
    "INSIGHTFACE_HOME": str(I),
    "HF_HOME": str(H),
    "TRANSFORMERS_CACHE": str(H / "transformers"),
    "TORCH_HOME": str(T),
    "MEDIAPIPE_HOME": str(M),
    "DLIB_DATA_DIR": str(D),
    "PIP_CACHE_DIR": str(PC),
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "ONNX_VERBOSE": "0",
    "TF_CPP_MIN_LOG_LEVEL": "2",
})

V = "1.12.0"


def bn():
    """Print a compact startup banner with the current weight count."""
    n = (len(list(W.rglob("*.onnx"))) + len(list(W.rglob("*.h5")))) if W.exists() else 0
    print(f"\n\033[96mFace Similarity Lab v{V}\033[0m")
    print(f" p:{P}")
    print(f" c:{C}")
    if n >= 15:
        print(f" \033[92m✓ {n} weights\033[0m")
    else:
        print(f" \033[93m⚠ {n} weights — use Download button\033[0m")


bn()

# ═══════════════════════════════════════════════════════════════════════════
# DEEPFACE — import & offline guard
# ═══════════════════════════════════════════════════════════════════════════

try:
    print("importing DeepFace...", flush=True)
    from deepface import DeepFace
    print("DeepFace ready", flush=True)
except Exception as e:
    print(f"DeepFace import failed: {e}", flush=True)
    DeepFace = None

if DeepFace is not None:
    # Block unexpected downloads from inside DeepFace so a missing weight
    # surfaces as a clear error instead of a long hang.
    import requests as _rq
    _og = _rq.get

    def _bg(u, *a, **k):
        if any(s in u for s in ("/releases/download/", "github.com", "huggingface.co")):
            raise RuntimeError(
                f"Missing weight: {u.rsplit('/', 1)[-1]} — use Download button"
            )
        return _og(u, *a, **k)

    _rq.get = _bg

# ═══════════════════════════════════════════════════════════════════════════
# THIRD-PARTY IMPORTS
# ═══════════════════════════════════════════════════════════════════════════

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

# ═══════════════════════════════════════════════════════════════════════════
# MODEL REGISTRY
# ═══════════════════════════════════════════════════════════════════════════
#
# `thr` is the calibrated same-person distance threshold per model. A pair
# whose model distance equals `thr` scores 0.5 (see `ps()`). This keeps the
# UI interpretation identical across wildly different embedding spaces.

MODELS = {
    "Facenet512":     dict(lib="deepface",        thr=.30,  label="FaceNet-512",   speed=3, acc=5),
    "ArcFace":        dict(lib="deepface",        thr=.68,  label="ArcFace",       speed=3, acc=5),
    "GhostFaceNet":   dict(lib="deepface",        thr=.65,  label="GhostFaceNet",  speed=4, acc=4),
    "SFace":          dict(lib="deepface",        thr=.593, label="SFace",         speed=5, acc=3),
    "Facenet":        dict(lib="deepface",        thr=.40,  label="FaceNet-128",   speed=4, acc=4),
    "VGG-Face":       dict(lib="deepface",        thr=.68,  label="VGG-Face",      speed=2, acc=4),
    "OpenFace":       dict(lib="deepface",        thr=.10,  label="OpenFace",      speed=5, acc=2),
    "DeepFace":       dict(lib="deepface",        thr=.23,  label="DeepFace",      speed=1, acc=3),
    "DeepID":         dict(lib="deepface",        thr=.015, label="DeepID",        speed=5, acc=2),
    "Dlib":           dict(lib="deepface",        thr=.07,  label="Dlib",          speed=4, acc=4),
    "face_recognition": dict(lib="face_recognition", thr=.07, label="dlib",        speed=4, acc=4),
    "InsightFace":    dict(lib="insightface",     thr=.60,  label="InsightFace",   speed=2, acc=5),
}

# Pip packages to install for a given model key.
PIP = {
    "Dlib": ["dlib", "deepface"],
    "face_recognition": ["face_recognition", "dlib", "deepface"],
    "InsightFace": ["insightface", "onnxruntime"],
}
for _k in ("Facenet512", "ArcFace", "GhostFaceNet", "SFace", "Facenet",
           "VGG-Face", "OpenFace", "DeepFace", "DeepID", "deepface"):
    PIP[_k] = ["deepface"]

# Curated model presets shown as buttons in the UI.
PRESETS = {
    "fast":       ["SFace"],
    "balanced":   ["Facenet512"],
    "accurate":   ["Facenet512", "ArcFace"],
    "ultra":      ["Facenet512", "ArcFace", "VGG-Face", "GhostFaceNet"],
    "everything": list(MODELS),
}

# Supported detectors (DeepFace names + a couple of extras).
DETECTORS = [
    "opencv", "ssd", "mtcnn", "retinaface", "mediapipe", "yunet",
    "centerface", "fastmtcnn", "dlib",
    "yolov8n", "yolov8m", "yolov8l",
    "yolov11n", "yolov11s", "yolov11m", "yolov11l",
]

# Cluster coloring — first cluster gets PALETTE[0], etc.
PALETTE = ["#7c9cff", "#3ddc97", "#ffc857", "#ff6b81", "#b07cff",
           "#4dd4e6", "#ff9f5a", "#a3e635"]
NEUTRAL = "#8f9bb8"

# Facial regions used for the quick face-likeness estimate.
REGIONS = {
    "forehead": (0, .25),
    "eyes":     (.25, .45),
    "nose":     (.42, .70),
    "lips":     (.68, .85),
    "chin":     (.82, 1.0),
}

# Resource limits.
MAX_FACES = 32       # cap on faces processed per analyze()
MAX_SIDE = 960       # cap on the longest side of input images

DEFAULT_DETECTORS = ["retinaface"]

# ═══════════════════════════════════════════════════════════════════════════
# IN-MEMORY STATE
# ═══════════════════════════════════════════════════════════════════════════

LOCK = threading.Lock()        # serialize heavy DeepFace calls
_DLL = threading.Lock()        # download loop guard
REFS = []                      # captured reference faces (list of face dicts)

# Download / install progress — polled by the UI.
DL = {"running": False, "log": [], "pct": 0, "phase": "idle", "ok": None, "cur": ""}

_insight = None                # lazily-created InsightFace FaceAnalysis

app = FastAPI(title="Face Similarity Lab", version=V)

# ═══════════════════════════════════════════════════════════════════════════
# WEIGHT CATALOG
# ═══════════════════════════════════════════════════════════════════════════
#
# (filename, url, expected_size_bytes) tuples. Skipped when the existing file
# is at least 95% of the expected size.

WANT = [
    ("facenet512_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/facenet512_weights.onnx", 93956456),
    ("arcface_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/arcface_weights.onnx", 136588094),
    ("sface_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/face_recognition_sface_2021dec.onnx", 38696353),
    ("facenet_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/facenet_weights.onnx", 91197798),
    ("ghostfacenet_v1.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/ghostfacenet_v1.onnx", 17446081),
    ("openface_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/openface_weights.onnx", 14959233),
    ("vgg_face_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/vgg_face_weights.onnx", 537020358),
    ("deepid_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/deepid_weights.onnx", 1583279),
    ("VGGFace2_DeepFace_weights_val-0.9034.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/VGGFace2_DeepFace_weights_val-0.9034.onnx", 409674976),
    ("retinaface.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/retinaface.onnx", 117888450),
    ("mtcnn_pnet.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/mtcnn_pnet.onnx", 33109),
    ("mtcnn_rnet.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/mtcnn_rnet.onnx", 404172),
    ("mtcnn_onet.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/mtcnn_onet.onnx", 1560442),
    ("centerface.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/centerface.onnx", 7532772),
    ("yolov8n-face.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/yolov8n-face.onnx", 12396958),
    ("yolov8m-face.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/yolov8m-face.onnx", 103442441),
    ("yolov8l-face.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/yolov8l-face.onnx", 174523848),
    ("yolov11n-face.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/yolov11n-face.onnx", 10422118),
    ("yolov11s-face.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/yolov11s-face.onnx", 37745600),
    ("yolov11m-face.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/yolov11m-face.onnx", 80234411),
    ("yolov11l-face.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/yolov11l-face.onnx", 101281428),
    ("yunet.onnx",
     "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", 232589),
    ("age_model_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/age_model_weights.onnx", 538693014),
    ("gender_model_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/gender_model_weights.onnx", 1048001),
    ("emotion_model_weights.onnx",
     "https://github.com/serengil/deepface_models/releases/download/v1.0/emotion_model_weights.onnx", 3093410),
]

# ═══════════════════════════════════════════════════════════════════════════
# SMALL HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def inst(k: str) -> bool:
    """True if the backend packages for model `k` are importable."""
    lib = MODELS[k]["lib"]
    f = importlib.util.find_spec
    if lib == "deepface":
        if DeepFace is None:
            return False
        if k == "Dlib":
            return f("dlib") is not None
        return True
    if lib == "face_recognition":
        return f("face_recognition") is not None
    return f("insightface") is not None and f("onnxruntime") is not None


def sp(r) -> list[str]:
    """Split a string or list on commas and strip empties."""
    return [x.strip() for x in (r if isinstance(r, list) else str(r).split(",")) if x.strip()]


def wn(w: list, m: str):
    """Append a warning (truncated) to `w` if not already present."""
    m = m[:240]
    if m not in w:
        w.append(m)


def rm(raw, w: list) -> list[str]:
    """Resolve a requested model list → usable subset, recording warnings."""
    req = [m for m in dict.fromkeys(sp(raw)) if m in MODELS] or ["Facenet512"]
    use = [m for m in req if inst(m)]
    for m in req:
        if m not in use:
            wn(w, f"{MODELS[m]['label']} not installed")
    if not use:
        if DeepFace is None:
            raise RuntimeError("DeepFace not installed")
        use = ["Facenet512"]
        wn(w, "Used Facenet512")
    return use


def rd(raw) -> list[str]:
    """Resolve a requested detector list → valid subset (with defaults)."""
    return [d for d in dict.fromkeys(sp(raw)) if d in DETECTORS] or DEFAULT_DETECTORS


def dec(b: bytes):
    """Decode bytes → BGR ndarray, or None."""
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def db64(s: str):
    """Decode a data URL or bare base64 string → BGR ndarray."""
    return dec(base64.b64decode(s.split(",")[-1]))


def fit(i, s: int = MAX_SIDE):
    """Downscale an image so its longest side ≤ s (no upscaling)."""
    h, w = i.shape[:2]
    k = s / max(h, w)
    return cv2.resize(i, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else i


def b64(i, s: int | None = None, q: int = 82) -> str:
    """Encode an image as a JPEG data URL (optionally resize first)."""
    if s:
        i = fit(i, s)
    ok, buf = cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def th(c, s: int = 112) -> str:
    """Small square thumbnail of a face crop as a data URL."""
    return b64(cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA), q=80)


def un(v):
    """L2-normalize an embedding."""
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def hx(b) -> str | None:
    """BGR ndarray → '#rrggbb' string."""
    return None if b is None else "#%02x%02x%02x" % (int(b[2]), int(b[1]), int(b[0]))


def vd(s: float) -> str:
    """Human verdict for a calibrated score."""
    return "Strong" if s >= .65 else "Resemblance" if s >= .5 else "Weak" if s >= .35 else "Different"


def io(a, b) -> float:
    """Intersection-over-Union for two [x, y, w, h] boxes."""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    n = ix * iy
    u = a[2] * a[3] + b[2] * b[3] - n
    return n / u if u > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════
# EMBEDDINGS — per-backend
# ═══════════════════════════════════════════════════════════════════════════

def emb(c, m: str):
    """Compute a normalized embedding for a face crop with model `m`."""
    global _insight
    lib = MODELS[m]["lib"]

    if lib == "deepface":
        r = DeepFace.represent(
            img_path=c, model_name=m, detector_backend="skip",
            enforce_detection=False, align=False,
        )
        return un(r[0]["embedding"])

    if lib == "face_recognition":
        import face_recognition
        rgb = cv2.cvtColor(cv2.resize(c, (150, 150)), cv2.COLOR_BGR2RGB)
        e = face_recognition.face_encodings(
            rgb, known_face_locations=[(0, 150, 150, 0)]
        )
        return un(e[0]) if e else None

    # InsightFace (buffalo_l) — lazily created, cached in _insight.
    from insightface.app import FaceAnalysis
    if _insight is None:
        _insight = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        _insight.prepare(ctx_id=-1, det_size=(320, 320))
    p = int(.3 * max(c.shape[:2]))
    padded = cv2.copyMakeBorder(c, p, p, p, p, cv2.BORDER_CONSTANT)
    f = _insight.get(padded)
    return un(f[0].normed_embedding) if f else None


# ═══════════════════════════════════════════════════════════════════════════
# DETECTION & FACE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

def ext(img, src: int, name: str, models: list[str], dets: list[str], w: list) -> list[dict]:
    """Detect faces in one image and compute embeddings for each.

    Detections from multiple backends are merged by IoU > 0.4; the surviving
    box keeps the set of detectors that found it and the highest confidence.
    """
    dfm = [m for m in models if MODELS[m]["lib"] == "deepface"]
    pri = next((m for m in dfm if m != "Dlib"), dfm[0] if dfm else "SFace")
    cs = []

    # 1) Run every requested detector (using the primary DeepFace model).
    for d in dets:
        try:
            res = DeepFace.represent(
                img_path=img, model_name=pri, detector_backend=d,
                enforce_detection=False, align=True,
            )
        except Exception as e:
            wn(w, f"Det '{d}': {type(e).__name__}")
            continue
        for r in res:
            cf = float(r.get("face_confidence", 1) or 0)
            a = r["facial_area"]
            x, y, ww, hh = (max(0, int(a[k])) for k in ("x", "y", "w", "h"))
            if cf <= 0 or ww < 20 or hh < 20:
                continue
            cs.append(dict(det=d, conf=cf, box=[x, y, ww, hh], emb=r["embedding"]))

    # 2) Merge overlapping detections (IoU > 0.4) — keep the highest-conf box
    #    and record every detector that contributed.
    cs.sort(key=lambda c: (-c["conf"], -c["box"][2] * c["box"][3]))
    kp = []
    for c in cs:
        for k in kp:
            if io(k["box"], c["box"]) > .4:
                k["found"].add(c["det"])
                break
        else:
            c["found"] = {c["det"]}
            kp.append(c)

    # 3) Left-to-right ordering for stable person numbering.
    kp.sort(key=lambda c: c["box"][0])

    # 4) For each kept face, compute all requested embeddings.
    fs = []
    for c in kp:
        x, y, ww, hh = c["box"]
        cr = img[y:y + hh, x:x + ww]
        if cr.size == 0:
            continue
        es = {}
        for m in models:
            try:
                e = un(c["emb"]) if m == pri else emb(cr, m)
                if e is not None:
                    es[m] = e
            except Exception as ex:
                wn(w, f"{m}: {type(ex).__name__}")
        if not es:
            continue

        # Sharpness — Laplacian variance on a 112×112 grayscale copy.
        g = cv2.cvtColor(cr, cv2.COLOR_BGR2GRAY)
        sh = float(cv2.Laplacian(cv2.resize(g, (112, 112)), cv2.CV_64F).var())

        # A "hair" strip above the crop — used only for colour comparison.
        hr = img[max(0, y - int(.3 * hh)):y + int(.05 * hh),
                 x + int(.2 * ww):x + int(.8 * ww)]

        fs.append(dict(
            src=src, source=name, box=[x, y, ww, hh], embs=es, crop=cr, hair=hr,
            det=sorted(c["found"]), conf=round(cf, 3), sharp=round(sh, 1),
            quality="Sharp" if sh >= 80 else "Soft" if sh >= 30 else "Blurry",
        ))
    return fs


# ═══════════════════════════════════════════════════════════════════════════
# SCORING & COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def ps(f1, f2, ms):
    """Calibrated match probability for two faces across models `ms`.

    For each model: distance d, threshold t, score = 1 / (1 + e^(8(d/t - 1))).
    The ensemble score is the mean across models. Returns (score, per_model).
    """
    p = {}
    for m in ms:
        if m in f1["embs"] and m in f2["embs"]:
            d = 1 - float(np.dot(f1["embs"][m], f2["embs"][m]))
            t = MODELS[m]["thr"]
            p[m] = {
                "cos":  round(1 - d, 4),
                "dist": round(d, 4),
                "thr":  t,
                "score": round(1 / (1 + math.exp(8 * (d / t - 1))), 4),
            }
    if not p:
        return None
    return float(np.mean([v["score"] for v in p.values()])), p


def gy(c):
    """Histogram-equalized 96×96 grayscale face, as float32."""
    return cv2.equalizeHist(
        cv2.cvtColor(cv2.resize(c, (96, 96)), cv2.COLOR_BGR2GRAY)
    ).astype(np.float32)


def rs(c1, c2) -> dict:
    """Region-wise structural similarity (5 facial strips)."""
    g1, g2, o = gy(c1), gy(c2), {}
    for n, (a, b) in REGIONS.items():
        p1 = g1[int(a * 96):int(b * 96)]
        p2 = g2[int(a * 96):int(b * 96)]
        p1 = (p1 - p1.mean()) / (p1.std() + 1e-6)
        p2 = (p2 - p2.mean()) / (p2.std() + 1e-6)
        o[n] = round(float((np.mean(p1 * p2) + 1) / 2), 3)
    return o


def mb(r):
    """Mean BGR colour of a pixel region (None if empty)."""
    return None if r is None or r.size == 0 else r.reshape(-1, 3).mean(axis=0)


def fc(f) -> dict:
    """Skin / lips / hair mean colours for a face."""
    c = f["crop"]
    h, w = c.shape[:2]
    return {
        "skin": mb(c[int(.45 * h):int(.65 * h), int(.2 * w):int(.8 * w)]),
        "lips": mb(c[int(.72 * h):int(.84 * h), int(.35 * w):int(.65 * w)]),
        "hair": mb(f["hair"]),
    }


def cs(b1, b2):
    """Colour similarity in CIELAB (0..1, 1 = identical)."""
    if b1 is None or b2 is None:
        return None
    l1, l2 = (
        cv2.cvtColor(np.uint8([[b]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        for b in (b1, b2)
    )
    return round(float(max(0, 1 - np.linalg.norm(l1 - l2) / 100)), 3)


def at(c):
    """Estimate age / gender / emotion for a face crop."""
    try:
        r = DeepFace.analyze(
            img_path=c, actions=["age", "gender", "emotion"],
            detector_backend="skip", enforce_detection=False, silent=True,
        )
        r = r[0] if isinstance(r, list) else r
        g = r.get("gender") or {}
        em = r.get("emotion") or {}
        return {
            "age": int(r["age"]),
            "gender": r["dominant_gender"],
            "gender_conf": round(float(max(g.values())), 1) if isinstance(g, dict) and g else None,
            "emotion": r["dominant_emotion"],
            "emotions": [[k, round(float(v), 1)] for k, v in
                         sorted(em.items(), key=lambda kv: -kv[1])[:3]],
        }
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS — the big one
# ═══════════════════════════════════════════════════════════════════════════

def an(fs: list[dict], im: dict, ms: list[str], ds: list[str], th_: float, atr: bool, w: list) -> dict:
    """Score every pair, cluster, and build the full report structure."""
    n = len(fs)
    base = {"models": ms, "detectors": ds, "threshold": th_, "warnings": w}
    if n == 0:
        return {**base, "faces": [], "previews": [], "matrix": [],
                "matrices": {}, "clusters": [], "pairs": [], "summary": ["No faces found."]}

    S = np.eye(n)                                      # ensemble score matrix
    ps_ = []                                           # per-pair objects
    Mm = {m: [[1.0 if m in fs[i]["embs"] and i == j else None for j in range(n)]
              for i in range(n)] for m in ms}          # per-model matrices
    cl = [fc(f) for f in fs]                           # face colours
    N = lambda k: f"Person {k+1}"                      # person label helper

    # ── Score every pair ──────────────────────────────────────────────────
    for i in range(n):
        for j in range(i + 1, n):
            sc, pr = ps(fs[i], fs[j], ms) or (0.0, {})
            S[i, j] = S[j, i] = sc
            for m, v in pr.items():
                Mm[m][i][j] = Mm[m][j][i] = v["score"]

            # Extra signals
            rg = rs(fs[i]["crop"], fs[j]["crop"])
            co = {k: cs(cl[i][k], cl[j][k]) for k in ("skin", "lips", "hair")}
            spr = round(max(v["score"] for v in pr.values()) - min(v["score"] for v in pr.values()), 3) if pr else 0
            ro = sorted(rg.items(), key=lambda kv: -kv[1])

            # Human-readable text
            t = f"{N(i)} and {N(j)} score {sc*100:.0f}% ({vd(sc).lower()})."
            if len(pr) > 1:
                t += " Models: " + ", ".join(f"{m} {v['score']*100:.0f}%" for m, v in pr.items())
                t += (" - agree." if spr < .2 else f" - disagree (spread {spr*100:.0f}%).")
            t += (f" Most alike: {ro[0][0]} ({ro[0][1]*100:.0f}%) & "
                  f"{ro[1][0]} ({ro[1][1]*100:.0f}%); least: {ro[-1][0]} ({ro[-1][1]*100:.0f}%).")
            sm = [k for k, v in co.items() if v is not None and v >= .85]
            md = [k for k, v in co.items() if v is not None and .7 <= v < .85]
            df = [k for k, v in co.items() if v is not None and v < .7]
            t += f" Colour: similar {', '.join(sm) or 'none'}"
            if md: t += f"; moderate {', '.join(md)}"
            if df: t += f"; different {', '.join(df)}"
            t += "."
            if "Blurry" in (fs[i]["quality"], fs[j]["quality"]):
                t += " Note: blurry lowers reliability."

            ps_.append({"i": i, "j": j, "score": round(sc, 4), "verdict": vd(sc),
                        "models": pr, "spread": spr, "regions": rg, "colors": co, "text": t})

    # ── Cluster by threshold ──────────────────────────────────────────────
    par = list(range(n))

    def fd(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for p in ps_:
        if p["score"] >= th_:
            par[fd(p["i"])] = fd(p["j"])
    gr = {}
    for k in range(n):
        gr.setdefault(fd(k), []).append(k)
    cl_ = list(gr.values())

    # Assign colors: multi-member clusters get palette colours; singletons muted.
    fcl, fgr, ci = {}, {}, 0
    for gi, g in enumerate(cl_):
        color = PALETTE[ci % len(PALETTE)] if len(g) > 1 else NEUTRAL
        ci += len(g) > 1
        for k in g:
            fcl[k], fgr[k] = color, gi

    # ── Summary ───────────────────────────────────────────────────────────
    by = {(p["i"], p["j"]): p for p in ps_}
    srt = sorted(ps_, key=lambda p: -p["score"])
    su = []
    for g in (c for c in cl_ if len(c) > 1):
        av = np.mean([by[(a, b)]["score"] for a in g for b in g if a < b])
        su.append(", ".join(N(k) for k in g[:-1]) + " and " + N(g[-1]) +
                  f" form a group (avg {av*100:.0f}%).")
    sn = [N(g[0]) for g in cl_ if len(g) == 1]
    if sn:
        su.append(f"{', '.join(sn)} {'is' if len(sn) == 1 else 'are'} not similar enough to join.")
    if ps_:
        np_ = sum(p["score"] >= th_ for p in ps_)
        su.append(f"{len(ps_)} pairs; {np_} reach {th_*100:.0f}%; "
                  f"avg {np.mean([p['score'] for p in ps_])*100:.0f}%.")
        su.append(f"Strongest: {N(srt[0]['i'])} & {N(srt[0]['j'])} ({srt[0]['score']*100:.0f}%). "
                  f"Weakest: {N(srt[-1]['i'])} & {N(srt[-1]['j'])} ({srt[-1]['score']*100:.0f}%).")

    # ── Per-face profiles ─────────────────────────────────────────────────
    of = []
    for k, f in enumerate(fs):
        a_ = at(f["crop"]) if atr else None
        od = sorted((j for j in range(n) if j != k), key=lambda j: -S[k][j])
        rk = [[j, round(float(S[k][j]), 4)] for j in od]
        c_ = [N(x) for x in cl_[fgr[k]] if x != k]
        t = (f"{N(k)} from {f['source']}, found by {', '.join(f['det'])} "
             f"(conf {f['conf']}), {f['box'][2]}x{f['box'][3]}px, "
             f"{f['quality'].lower()} (sharp {f['sharp']}).")
        if a_:
            t += f" Est. {a_['age']}y, {a_['gender'].lower()}, mostly {a_['emotion']}."
        if rk:
            t += f" Closest {N(rk[0][0])} ({rk[0][1]*100:.0f}%)"
            if len(rk) > 1:
                t += f", then {N(rk[1][0])} ({rk[1][1]*100:.0f}%)"
            t += f"; least {N(rk[-1][0])} ({rk[-1][1]*100:.0f}%)."
        t += f" Group: {', '.join(c_)}." if c_ else " Group: none."
        of.append({
            "id": k, "source": f["source"], "thumb": th(f["crop"]),
            "quality": f["quality"], "sharp": f["sharp"], "box": f["box"],
            "det": f["det"], "conf": f["conf"], "color": fcl[k], "cluster": fgr[k],
            "colors": {a: hx(b) for a, b in cl[k].items()}, "attrs": a_,
            "ranking": rk, "models": sorted(f["embs"]), "profile": t,
        })

    # ── Previews with boxes ───────────────────────────────────────────────
    pv = []
    for sid, im_ in im.items():
        vi = im_.copy()
        for k, f in enumerate(fs):
            if f["src"] != sid:
                continue
            x, y, ww, hh = f["box"]
            h_ = fcl[k]
            bg = (int(h_[5:7], 16), int(h_[3:5], 16), int(h_[1:3], 16))
            tk = max(2, vi.shape[1] // 250)
            cv2.rectangle(vi, (x, y), (x + ww, y + hh), bg, tk)
            cv2.putText(vi, f"P{k+1}", (x + 4, y + max(18, hh // 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(.6, vi.shape[1] / 900), bg, tk, cv2.LINE_AA)
        pv.append({
            "name": next((f["source"] for f in fs if f["src"] == sid), f"image {sid+1}"),
            "img": b64(vi, 900),
        })

    return {
        **base,
        "faces": of,
        "previews": pv,
        "matrix": np.round(S, 3).tolist(),
        "matrices": Mm,
        "clusters": cl_,
        "pairs": ps_,
        "summary": su,
    }


def ra(bl, ms, ds, th_, at_):
    """Top-level analyze() — decode images, extract faces, score."""
    t0, fs, im, w = time.time(), [], {}, []
    ms_, ds_ = rm(ms, w), rd(ds)
    if DeepFace is None:
        raise RuntimeError("DeepFace not installed")

    print(f"analyze · models={ms_} · dets={ds_} · images={len(bl)}", flush=True)

    with LOCK:
        for k, (nm_, d) in enumerate(bl):
            im_ = dec(d)
            if im_ is None:
                wn(w, f"{nm_} unreadable")
                continue
            im[k] = fit(im_)
            fs += ext(im[k], k, nm_, ms_, ds_, w)

        tot = len(fs)
        r = an(fs[:MAX_FACES], im, ms_, ds_, th_, at_, w)

    print(f"done · {tot} faces", flush=True)
    r.update(elapsed=round(time.time() - t0, 2),
             truncated=tot > MAX_FACES, detected=tot)
    return r


def rl(img, ms, ds):
    """Live compare — match faces in a frame against captured references."""
    w = []
    ms_, ds_ = rm(ms, w), rd(ds)
    im_ = fit(db64(img), 640)

    with LOCK:
        lv = ext(im_, 0, "live", ms_, ds_, w)

    o = []
    for f in lv:
        b = None
        for ri, r in enumerate(REFS):
            p = ps(f, r, ms_)
            if p and (b is None or p[0] > b[1]):
                b = (ri, p[0])
        o.append({
            "box": f["box"],
            "ref": b[0] if b else None,
            "score": round(b[1], 4) if b else None,
            "verdict": vd(b[1]) if b else None,
            "det": f["det"],
        })
    return {"w": im_.shape[1], "h": im_.shape[0], "faces": o, "warnings": w}


def rp():
    """Small thumbnails for the captured reference faces."""
    return [th(r["crop"], 72) for r in REFS]


# ═══════════════════════════════════════════════════════════════════════════
# WEIGHT DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════

def _dl():
    """Download every weight file listed in WANT, updating DL as it goes."""
    if not _DLL.acquire(blocking=False):
        return
    try:
        DL.update(running=True, log=[], pct=0, phase="starting", ok=None, cur="")
        total = len(WANT)
        for i, (name, url, size) in enumerate(WANT):
            dest = W / name
            DL["cur"] = name

            # Skip if already present and at least 95% of the expected size.
            if dest.exists() and dest.stat().st_size >= size * 0.95:
                DL["log"].append(f"✓ {name}")
                DL["pct"] = min(100, int((i + 1) / total * 100))
                continue

            if dest.exists():
                dest.unlink()
            DL["log"].append(f"↓ {name} (~{size//1024//1024} MB)")

            try:
                tmp = dest.with_suffix(dest.suffix + ".part")
                with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                    read = 0
                    chunk = 1 << 20
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
                        read += len(b)
                        DL["pct"] = min(
                            100,
                            int((i + (read / size if size > 0 else 0)) / total * 100),
                        )
                tmp.rename(dest)
                DL["log"].append(f"✓ {name}")
            except Exception as e:
                DL["log"].append(f"✗ {name}: {type(e).__name__}")
                for p in W.glob(name + "*"):
                    p.unlink(missing_ok=True)
            DL["pct"] = min(100, int((i + 1) / total * 100))

        DL.update(running=False, phase="done", ok=True, pct=100, cur="")
        importlib.invalidate_caches()
    finally:
        _DLL.release()


# ═══════════════════════════════════════════════════════════════════════════
# API — request models & helper
# ═══════════════════════════════════════════════════════════════════════════

class Frame(BaseModel):
    """JSON body for reference/live endpoints."""
    image: str = ""
    models: list[str] = ["Facenet512"]
    detectors: list[str] = ["retinaface"]


class Url(BaseModel):
    """JSON body for the IP-camera endpoint."""
    url: str


class Tgt(BaseModel):
    """JSON body for pip install."""
    target: str


def sf(fn, *a):
    """Run fn safely — convert exceptions into {'error': ...}."""
    try:
        return fn(*a)
    except Exception as e:
        print(f"{type(e).__name__}: {e}", flush=True)
        return {"error": f"{type(e).__name__}: {e}"}


@app.get("/api/info")
def info():
    """Capabilities + installation status of every model / detector."""
    global DeepFace
    if DeepFace is None and importlib.util.find_spec("deepface"):
        try:
            from deepface import DeepFace as _D
            DeepFace = _D
        except Exception as e:
            print("DeepFace still failing:", e, flush=True)
    return {
        "version": V,
        "detectors": DETECTORS,
        "default_detectors": DEFAULT_DETECTORS,
        "presets": PRESETS,
        "deepface": DeepFace is not None,
        "models": {
            k: {
                "label": v["label"], "speed": v["speed"], "acc": v["acc"],
                "installed": inst(k), "pip": " ".join(PIP.get(k, ["deepface"])),
            } for k, v in MODELS.items()
        },
    }


@app.post("/api/download_all")
def dl_all():
    """Start the weight download loop (if not already running)."""
    if DL["running"]:
        return {"error": "Already running"}
    threading.Thread(target=_dl, daemon=True).start()
    return {"started": True, "total": len(WANT)}


@app.get("/api/download_all/status")
def dl_status():
    """Poll the current download / install progress."""
    return DL


@app.post("/api/install")
def install(d: Tgt):
    """Install a pip package set for the requested model key."""
    if d.target not in PIP:
        return {"error": "Unknown target"}
    if DL["running"]:
        return {"error": "Task running"}

    def go():
        DL.update(running=True, log=[f"$ pip install --upgrade {' '.join(PIP[d.target])}"],
                  pct=0, phase="pip", ok=None, cur=d.target)
        try:
            import subprocess
            p = subprocess.Popen(
                [sys.executable, "-m", "pip", "install", "--upgrade", *PIP[d.target]],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            for ln in p.stdout:
                DL["log"] = (DL["log"] + [ln.rstrip()])[-200:]
            p.wait()
            DL["ok"] = p.returncode == 0
            DL["phase"] = "done" if DL["ok"] else "failed"
            DL["pct"] = 100
        except Exception as e:
            DL["log"].append(f"{type(e).__name__}")
            DL["ok"] = False
            DL["phase"] = "failed"

        importlib.invalidate_caches()
        global DeepFace
        if DeepFace is None and importlib.util.find_spec("deepface"):
            try:
                from deepface import DeepFace as _D
                DeepFace = _D
            except Exception:
                pass
        DL["running"] = False

    threading.Thread(target=go, daemon=True).start()
    return {"started": True}


@app.post("/api/analyze")
async def analyze(
    files: list[UploadFile] = File(...),
    models: str = Form("Facenet512"),
    detectors: str = Form("retinaface"),
    threshold: float = Form(.5),
    attributes: bool = Form(False),
):
    """Batch analyze uploaded images."""
    bl = [(f.filename or "image", await f.read()) for f in files]
    return await run_in_threadpool(sf, ra, bl, models, detectors, threshold, attributes)


@app.post("/api/reference")
def reference(d: Frame):
    """Capture reference faces from a live frame."""
    def go():
        w = []
        ms, ds = rm(d.models, w), rd(d.detectors)
        im_ = fit(db64(d.image), 640)
        with LOCK:
            nw = ext(im_, 0, "reference", ms, ds, w)
        REFS.extend(nw)
        return {"added": len(nw), "refs": rp(), "warnings": w}
    return sf(go)


@app.post("/api/reference/clear")
def ref_clear():
    """Forget all captured references."""
    REFS.clear()
    return {"refs": []}


@app.post("/api/live")
def live(d: Frame):
    """Compare a live frame against the captured references."""
    return sf(rl, d.image, d.models, d.detectors)


@app.post("/api/ipcam")
def ipcam(d: Url):
    """Grab a single frame from an RTSP/HTTP camera URL."""
    c = cv2.VideoCapture(d.url)
    ok, f = c.read()
    c.release()
    return {"image": b64(fit(f, 1280))} if ok else {"error": "Cannot read camera"}


# ═══════════════════════════════════════════════════════════════════════════
# FRONTEND — a single-file SPA embedded as a raw string
# ═══════════════════════════════════════════════════════════════════════════
#
# Uses plain ES2020 JS (no build step) and a small CSS theme.
# Design notes:
#   - Tabs: Analyze / Live / Help
#   - Analyze: drag/drop, model & detector pickers, threshold slider,
#     results table with pair details, matrices, exports
#   - Live: camera / IP-cam preview, references, auto-compare loop
#   - All state persisted in localStorage under "fsl3"

HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Face Similarity Lab</title><style>
:root{--bg:#0b0f1a;--c:#141b2e;--c2:#1b2540;--l:#273250;--f:#e9edf8;--m:#8f9bb8;--a:#7c9cff;--a2:#b07cff;--ok:#3ddc97;--w:#ffc857;--b:#ff6b81}
@media(prefers-color-scheme:light){:root{--bg:#f3f5fb;--c:#fff;--c2:#eef1fa;--l:#dde3f1;--f:#141a2c;--m:#62708f}}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:radial-gradient(1100px 500px at 15% -10%,rgba(124,156,255,.16),transparent),var(--bg);color:var(--f);font:15px/1.45 system-ui,sans-serif}
.w{max-width:1000px;margin:auto;padding:16px 14px 90px}header{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:6px 0 14px}
.lg{width:42px;height:42px;border-radius:13px;background:linear-gradient(135deg,var(--a),var(--a2));display:grid;place-items:center;font-size:22px}
h1{font-size:21px;margin:0;background:linear-gradient(90deg,var(--a),var(--a2));-webkit-background-clip:text;background-clip:text;color:transparent}
.p{font-size:12px;padding:3px 9px;border-radius:99px;background:var(--c2);color:var(--m);border:1px solid var(--l)}.p.ok{color:var(--ok)}.p.bad{color:var(--b)}
nav{display:flex;gap:6px;background:var(--c);padding:5px;border-radius:14px;border:1px solid var(--l);margin-bottom:14px;position:sticky;top:8px;z-index:5}
.t{flex:1;border:0;background:none;color:var(--m);padding:9px;border-radius:10px;font:inherit;font-weight:600;cursor:pointer}.t.on{background:linear-gradient(135deg,var(--a),var(--a2));color:#fff}
.card{background:var(--c);border:1px solid var(--l);border-radius:16px;padding:14px;margin:12px 0}.card.wn{border-color:var(--w)}
h2{font-size:15px;margin:0 0 10px}h3{font-size:13px;margin:12px 0 6px;color:var(--m);text-transform:uppercase;letter-spacing:.05em}
.r{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:4px 0}.g{flex:1}
button,select,input[type=text]{font:inherit;color:var(--f);background:var(--c2);border:1px solid var(--l);border-radius:11px;padding:8px 12px}
button{cursor:pointer;font-weight:600}button:hover{border-color:var(--a)}button:disabled{opacity:.5}button.s{padding:4px 9px;font-size:12px}
.btn{background:linear-gradient(135deg,var(--a),var(--a2));color:#fff;border:0}.sg button.on,.fc.on{background:var(--a);color:#fff;border-color:var(--a)}
.dr{border:2px dashed var(--l);border-radius:16px;padding:22px;text-align:center;color:var(--m);cursor:pointer;transition:.15s}.dr.ov{border-color:var(--a);background:rgba(124,156,255,.08);color:var(--f)}
.th{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}.th div{position:relative}.th img{width:70px;height:70px;object-fit:cover;border-radius:12px;border:1px solid var(--l);display:block}
.th b{position:absolute;top:-6px;right:-6px;background:var(--b);color:#fff;width:20px;height:20px;border-radius:50%;font-size:13px;display:grid;place-items:center;cursor:pointer}
.mo,.dt{display:grid;grid-template-columns:repeat(auto-fill,minmax(235px,1fr));gap:8px}.dt{grid-template-columns:repeat(auto-fill,minmax(130px,1fr))}
.mi{display:flex;gap:9px;align-items:center;background:var(--c2);border:1px solid var(--l);border-radius:12px;padding:8px 11px;cursor:pointer}.mi span{flex:1;min-width:0}.mi small{display:block;color:var(--m);font-size:11px}
.bd{font-size:11px;padding:2px 7px;border-radius:99px;border:1px solid var(--l);color:var(--m);flex:none}.bd.ok{color:var(--ok);border-color:var(--ok)}
input[type=range]{width:100%;accent-color:var(--a)}input[type=checkbox]{accent-color:var(--a);width:17px;height:17px;flex:none}
pre{background:#000;color:#9be29b;border-radius:10px;padding:10px;max-height:180px;overflow:auto;font-size:11px;white-space:pre-wrap}
.st{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}.s1{background:var(--c2);border-radius:14px;padding:12px}.s1 b{display:block;font-size:24px}.s1 span{color:var(--m);font-size:12px}
.fp{display:flex;gap:12px;background:var(--c2);border-radius:14px;padding:12px;margin:10px 0;border-left:5px solid var(--c);align-items:center}.fp>img{width:92px;height:92px;border-radius:14px;object-fit:cover;flex:none}.fp .fb{flex:1;min-width:0}
.ch{width:16px;height:16px;border-radius:50%;border:1px solid var(--l);display:inline-block;vertical-align:-3px}
.pv{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px}.pv img{width:100%;border-radius:12px}
.gr{display:inline-block;padding:6px 12px;border-radius:99px;margin:3px;font-weight:600;border:2px solid var(--c)}
table{border-collapse:separate;border-spacing:3px;font-size:12px}th{color:var(--m);font-weight:600;padding:4px 6px}
.mx td{text-align:center;padding:9px 8px;border-radius:8px;color:#fff;font-weight:700;cursor:pointer;min-width:40px}.mx td:hover{outline:2px solid var(--f)}
.mt td,.mt th{padding:4px 10px;text-align:left}
.su li{margin:7px 0}.br{height:9px;border-radius:5px;background:var(--c2);overflow:hidden;flex:1;min-width:60px}.br i{display:block;height:100%;background:linear-gradient(90deg,var(--a),var(--a2));border-radius:5px;transition:width .3s ease}
.lb{width:96px;color:var(--m);font-size:13px}.vl{width:44px;text-align:right;font-size:13px}
details.pc{background:var(--c2);border-radius:14px;padding:10px 12px;margin:10px 0}details.pc summary{cursor:pointer;display:flex;gap:10px;align-items:center;flex-wrap:wrap;list-style:none}details.pc summary img{width:48px;height:48px;border-radius:10px;object-fit:cover}.b2{font-size:24px;font-weight:800}
.stg{position:relative;background:#000;border-radius:14px;overflow:hidden}.stg video,.stg img{width:100%;display:block;max-height:60vh;object-fit:contain}.stg canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.mr{transform:scaleX(-1)}
.lv li{list-style:none;margin:6px 0;padding:9px 12px;border-radius:12px;background:var(--c2)}.lv ul{padding:0;margin:0}
.sp{width:16px;height:16px;border:3px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:s .7s linear infinite;display:inline-block;vertical-align:-3px}@keyframes s{to{transform:rotate(360deg)}}
#tt{position:fixed;left:50%;bottom:22px;transform:translate(-50%,40px);background:var(--f);color:var(--bg);padding:10px 16px;border-radius:12px;opacity:0;transition:.25s;z-index:20;max-width:90vw}#tt.on{opacity:1;transform:translate(-50%,0)}
.m{color:var(--m)}.sm{font-size:13px}
.pb{height:14px;border-radius:7px;background:var(--c);border:1px solid var(--l);overflow:hidden;flex:none;width:100%;position:relative}.pb>i{display:block;height:100%;background:linear-gradient(90deg,var(--a),var(--a2));transition:width .25s ease}.pb>span{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:700;color:#fff;text-shadow:0 0 3px #000}
</style></head><body><div class="w">
<header><div class="lg">🧬</div><div><h1>Face Similarity Lab</h1><div class="m sm">Local-first face comparison studio</div></div><span class="p" id="ver"></span><span class="p" id="eng"></span></header>
<nav><button class="t on" data-t="analyze" onclick="tb('analyze')">🖼 Analyze</button><button class="t" data-t="live" onclick="tb('live')">📷 Live</button><button class="t" data-t="help" onclick="tb('help')">💡 Help</button></nav>
<section class="pn" id="p-analyze">
 <div class="card"><h2>1 · Add photos</h2><div class="dr" id="dr" onclick="$('#fi').click()">Drop images here, click to browse, or paste (Ctrl+V)<br><span class="sm">Any number of photos · any number of faces per photo</span></div><input id="fi" type="file" accept="image/*" multiple hidden><div class="th" id="th"></div></div>
 <div class="card wn" id="dlc"><h2>📥 Download all models &amp; weights</h2><div class="m sm" style="margin-bottom:8px">One click fetches every recognition model (9), every detector (retinaface, mtcnn, yolov8/11, centerface, yunet), and age/gender/emotion weights into <code>data/.deepface/weights/</code>. Existing files skipped.</div><div class="r"><button class="btn" id="dlb" onclick="doDl()">📥 Download all</button><span class="m sm" id="dls">Not started</span></div><div class="r" id="dlp" hidden style="margin-top:10px"><div class="pb"><i style="width:0%"></i><span>0%</span></div></div><div id="dll" hidden style="margin-top:8px"><h3>Log</h3><pre id="dlg"></pre></div></div>
 <div class="card"><h2>2 · Recognition models</h2><div class="r sg" id="ps"></div><div class="mo" id="mo" style="margin-top:8px"></div></div>
 <div class="card"><h2>3 · Face detectors</h2><div class="r"><button class="s" onclick="sd(['retinaface'])">RetinaFace (recommended)</button><button class="s" onclick="sd(['opencv','retinaface'])">Dual</button><button class="s" onclick="sd(['opencv','retinaface','mtcnn','ssd'])">Strong</button><button class="s" onclick="sd(INFO.detectors)">All</button><span class="p" id="dc"></span></div><div class="dt" id="dt" style="margin-top:8px"></div><h3>Strictness: <span id="tv"></span></h3><input type="range" id="tr" min="20" max="85" step="1"><div class="r" style="margin-top:8px"><label class="r"><input type="checkbox" id="at"> Estimate age / gender / emotion</label></div></div>
 <button class="btn" id="go" style="width:100%;padding:14px;font-size:16px" onclick="ra()">✨ Analyze faces</button><div id="out"></div>
</section>
<section class="pn" id="p-live" hidden>
 <div class="card"><h2>Camera</h2><div class="r"><select id="cm" class="g"></select><button onclick="sc()">▶ Start</button><button onclick="sp()">⏹ Stop</button></div><div class="r" style="margin:8px 0"><button onclick="tc()">🔦 Torch</button><button onclick="mi=!mi;vd.classList.toggle('mr',mi)">↔ Mirror</button><span class="m sm">Zoom</span><input type="range" id="zm" min="1" max="5" step=".1" value="1" class="g" oninput="sz(this.value)"></div><div class="r"><input type="text" id="ip" class="g" placeholder="rtsp:// or http://…/video"><button onclick="si()">Connect</button></div></div>
 <div class="stg"><video id="vd" autoplay playsinline muted hidden></video><img id="ipm" hidden><canvas id="ov"></canvas></div>
 <div class="card"><div class="r"><button onclick="cr()">📌 Capture reference</button><button onclick="clr()">🗑 Clear</button><button class="btn" id="ab" onclick="ta()">▶ Auto compare</button><button onclick="sn()">📥 Send to Analyze</button></div><div class="r" style="margin-top:8px"><span class="m sm">Interval</span><input type="range" id="iv" min="400" max="3000" step="100" value="1000" class="g"><span class="sm" id="ivv">1.0s</span></div><div class="th" id="rf"></div><div class="lv" id="lr"></div></div>
</section>
<section class="pn" id="p-help" hidden><div class="card su"><h2>How it works</h2><ul><li>Match score is calibrated per model: 50% = that model's own same-person threshold.</li><li>Download all fetches every weight once into data/.deepface/weights/. Existing files skipped.</li><li>Detectors are multi-select; overlapping faces merge (IoU &gt; 0.4).</li><li>Strictness controls both the Matches card and grouping.</li><li>Everything runs locally.</li></ul></div></section>
</div><div id="tt"></div>
<script>
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const post=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}).then(r=>r.json());
const nm=i=>'P'+(i+1),pc=v=>v==null?'–':Math.round(v*100)+'%';
let INFO={models:{},presets:{},detectors:[]},files=[],last=null,saved=false,pf=new Set(),mtab='ensemble';
let cfg={preset:'accurate',models:['Facenet512','ArcFace'],detectors:['retinaface'],thr:50,attrs:true};
try{const s=JSON.parse(localStorage.getItem('fsl3')||'null');if(s){Object.assign(cfg,s);saved=true}}catch(e){}
const save=()=>{try{localStorage.setItem('fsl3',JSON.stringify(cfg))}catch(e){}};
function toast(m){const t=$('#tt');t.textContent=m;t.classList.add('on');clearTimeout(toast.t);toast.t=setTimeout(()=>t.classList.remove('on'),3200)}
function tb(n){$$('.t').forEach(b=>b.classList.toggle('on',b.dataset.t===n));$$('.pn').forEach(p=>p.hidden=p.id!=='p-'+n)}
async function init(){
 try{INFO=await (await fetch('/api/info')).json()}catch(e){return toast('Backend unreachable')}
 $('#ver').textContent='v'+INFO.version;const e=$('#eng');e.className='p '+(INFO.deepface?'ok':'bad');e.textContent=INFO.deepface?'engine ready':'engine missing';
 if(!saved)cfg.detectors=INFO.default_detectors;
 $('#ps').innerHTML=Object.keys(INFO.presets).map(p=>`<button data-p="${p}" onclick="preset('${p}')">${p[0].toUpperCase()+p.slice(1)}</button>`).join('');
 $('#tr').value=cfg.thr;$('#tr').oninput=e=>{cfg.thr=+e.target.value;save();thrL()};thrL();
 $('#at').checked=cfg.attrs;$('#at').onchange=e=>{cfg.attrs=e.target.checked;save()};
 $('#iv').oninput=e=>$('#ivv').textContent=(e.target.value/1000).toFixed(1)+'s';
 rm_();rd_();pollDl();
}
function thrL(){$('#tv').textContent=cfg.thr+'% ('+(cfg.thr<40?'loose':cfg.thr<65?'balanced':'strict')+')'}
function preset(p){cfg.preset=p;cfg.models=[...INFO.presets[p]];save();rm_()}
function rm_(){
 $$('#ps button').forEach(b=>b.classList.toggle('on',b.dataset.p===cfg.preset));
 const eb=INFO.deepface?'':`<div class="card wn" style="margin:8px 0;padding:10px"><b>Engine missing:</b> DeepFace required. <button class="s" onclick="doDl()">Download all</button></div>`;
 const rows=Object.entries(INFO.models).map(([k,m])=>`<label class="mi"><input type="checkbox" value="${k}" ${cfg.models.includes(k)?'checked':''} ${m.installed?'':'disabled'}><span><b>${m.label}</b><small>speed ${m.speed}/5 · acc ${m.acc}/5${m.installed?'':' · not installed'}</small></span>${m.installed?'<span class="bd ok">✓</span>':`<button class="s" onclick="event.preventDefault();inst('${k}')">Install</button>`}</label>`).join('');
 $('#mo').innerHTML=eb+rows;
 $$('#mo input').forEach(i=>i.onchange=()=>{cfg.models=$$('#mo input:checked').map(x=>x.value);if(!cfg.models.length){cfg.models=['Facenet512'];rm_();return}cfg.preset='custom';save();$$('#ps button').forEach(b=>b.classList.remove('on'))});
}
function rd_(){$('#dt').innerHTML=INFO.detectors.map(d=>`<label class="mi"><input type="checkbox" value="${d}" ${cfg.detectors.includes(d)?'checked':''}><span><b>${d}</b></span></label>`).join('');const u=()=>{cfg.detectors=$$('#dt input:checked').map(x=>x.value);if(!cfg.detectors.length){cfg.detectors=['retinaface'];rd_();return}$('#dc').textContent=cfg.detectors.length+' selected';save()};$$('#dt input').forEach(i=>i.onchange=u);u()}
function sd(a){cfg.detectors=a.filter(d=>INFO.detectors.includes(d));save();rd_()}
async function doDl(){
 $('#dlb').disabled=true;
 const r=await post('/api/download_all',{});
 if(r.error){$('#dlb').disabled=false;return toast(r.error)}
 $('#dlp').hidden=false;$('#dll').hidden=false;$('#dls').textContent='Starting…';
 toast('Downloading all weights…');pollDl();
}
let dlT=null;
async function pollDl(){
 if(dlT)return;dlT=setInterval(async()=>{
  try{const s=await (await fetch('/api/download_all/status')).json();
   if(s.running||s.pct>0){
    $('#dlp').hidden=false;$('#dll').hidden=false;
    const p=Math.max(0,Math.min(100,s.pct||0));
    const bar=$('#dlp .pb');bar.querySelector('i').style.width=p+'%';bar.querySelector('span').textContent=p+'%';
    $('#dlg').textContent=(s.log||[]).join('\n');$('#dlg').scrollTop=1e9;
    $('#dls').textContent=s.running?(s.cur?`Downloading ${s.cur}…`:`${p}%`):(s.ok?'Done ✓':(s.phase==='failed'?'Failed':'Idle'));
    $('#dlb').disabled=s.running;
    if(!s.running&&p>=100){toast('All weights ready ✓');INFO=await (await fetch('/api/info')).json();rm_();rd_();const e=$('#eng');e.className='p '+(INFO.deepface?'ok':'bad');e.textContent=INFO.deepface?'engine ready':'engine missing'}
   }
  }catch(e){}
 },900);
}
async function inst(t){
 const r=await post('/api/install',{target:t});if(r.error)return toast(r.error);
 toast('Installing '+t+'…');pollDl();
}
function addFiles(l){[...l].filter(f=>f.type.startsWith('image/')).forEach(f=>files.push({file:f,url:URL.createObjectURL(f)}));rth()}
function rth(){$('#th').innerHTML=files.map((f,i)=>`<div><img src="${f.url}"><b onclick="files.splice(${i},1);rth()">×</b></div>`).join('')}
const dr=$('#dr');$('#fi').onchange=e=>{addFiles(e.target.files);e.target.value=''};
['dragover','dragenter'].forEach(t=>dr.addEventListener(t,e=>{e.preventDefault();dr.classList.add('ov')}));
['dragleave','drop'].forEach(t=>dr.addEventListener(t,e=>{e.preventDefault();dr.classList.remove('ov')}));
dr.addEventListener('drop',e=>addFiles(e.dataTransfer.files));
addEventListener('paste',e=>addFiles([...(e.clipboardData?.files||[])]));
async function ra(){
 if(!files.length)return toast('Add at least one photo');
 if(!cfg.models.length)return toast('Select at least one installed model');
 const b=$('#go');b.disabled=true;b.innerHTML='<span class="sp"></span> Analyzing…';
 try{const fd=new FormData();files.forEach(f=>fd.append('files',f.file,f.file.name));fd.append('models',cfg.models.join(','));fd.append('detectors',cfg.detectors.join(','));fd.append('threshold',cfg.thr/100);fd.append('attributes',cfg.attrs);render(await (await fetch('/api/analyze',{method:'POST',body:fd})).json())}catch(e){toast('Failed: '+e.message)}
 b.disabled=false;b.textContent='✨ Analyze faces';
}
const heat=v=>`hsl(${Math.round(v*140)} 62% 36%)`;
const bar=(l,v,ex='')=>v==null?'':`<div class="r"><span class="lb">${l}</span><div class="br"><i style="width:${v*100}%"></i></div><span class="vl">${pc(v)}</span>${ex}</div>`;
const chip=c=>c?`<span class="ch" style="background:${c}"></span> <small>${c}</small>`:'';
function render(r){
 last=r;pf=new Set();mtab='ensemble';const o=$('#out');
 if(r.error||r.detail)return o.innerHTML=`<div class="card">⚠️ ${esc(r.error||JSON.stringify(r.detail))}</div>`;
 const best=[...r.pairs].sort((a,b)=>b.score-a.score)[0];const gs=r.clusters.filter(c=>c.length>1).length;const thr=r.threshold;
 const mt=[...r.pairs].filter(p=>p.score>=thr).sort((a,b)=>b.score-a.score);
 let h=`<div class="card"><div class="st"><div class="s1"><b>${r.faces.length}</b><span>faces${r.truncated?` (of ${r.detected})`:''}</span></div><div class="s1"><b>${gs}</b><span>groups</span></div><div class="s1"><b>${r.pairs.length}</b><span>pairs</span></div><div class="s1"><b>${mt.length}</b><span>at ≥ ${Math.round(thr*100)}%</span></div><div class="s1"><b>${best?pc(best.score):'–'}</b><span>best${best?` ${nm(best.i)}–${nm(best.j)}`:''}</span></div><div class="s1"><b>${r.elapsed}s</b><span>${r.models.length} model · ${r.detectors.length} det</span></div></div><div class="m sm" style="margin-top:8px">Models: ${r.models.map(esc).join(', ')} · Detectors: ${r.detectors.map(esc).join(', ')}</div></div>`;
 if(r.warnings?.length)h+=`<div class="card wn"><h2>⚠️ Notices</h2><ul class="su">${r.warnings.map(w=>`<li>${esc(w)}</li>`).join('')}</ul></div>`;
 h+=`<div class="card"><h2>✅ Matches ≥ ${Math.round(thr*100)}% <span class="m sm">(${mt.length} of ${r.pairs.length})</span></h2>`;
 if(mt.length){h+=`<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px">`+mt.map(p=>{const a=r.faces[p.i],b=r.faces[p.j];return `<div class="fp" style="--c:${a.color};margin:0"><img src="${a.thumb}" style="width:64px;height:64px"><img src="${b.thumb}" style="width:64px;height:64px"><div class="fb"><b>${nm(p.i)} ↔ ${nm(p.j)}</b> <span class="b2" style="color:${heat(p.score).replace('36%','62%')}">${pc(p.score)}</span><div class="m sm">${esc(p.verdict)}</div><button class="s" onclick="op(${p.i},${p.j})">Full detail ↓</button></div></div>`}).join('')+`</div>`}else h+=`<div class="m">No pair reaches strictness (${Math.round(thr*100)}%).</div>`;
 h+=`</div>`;
 h+=`<div class="card"><h2>Detected faces</h2><div class="pv">${r.previews.map(p=>`<div><img src="${p.img}"><div class="m sm">${esc(p.name)}</div></div>`).join('')}</div></div>`;
 h+=`<div class="card"><h2>Face profiles</h2>${r.faces.map(profileCard).join('')}</div>`;
 h+=`<div class="card su"><h2>Report</h2><h3>Overview</h3><ul>${r.summary.map(s=>`<li>${esc(s)}</li>`).join('')}</ul><div>${r.clusters.map(g=>`<span class="gr" style="--c:${r.faces[g[0]].color}">${g.map(nm).join(' · ')}</span>`).join('')}</div><h3>Each person</h3><ul>${r.faces.map(f=>`<li>${esc(f.profile)}</li>`).join('')}</ul><h3>Each pair</h3><ul>${[...r.pairs].sort((a,b)=>b.score-a.score).map(p=>`<li>${esc(p.text)}</li>`).join('')}</ul><div class="r" style="margin-top:10px"><button onclick="ex('json')">⬇ JSON</button><button onclick="ex('csv')">⬇ CSV</button><button onclick="ex('txt')">⬇ TXT</button><button onclick="cp()">📋 Copy</button></div></div>`;
 if(r.faces.length>1)h+=`<div class="card"><h2>Matrices <span class="m sm">tap cell for pair</span></h2><div class="r sg" id="mtabs"></div><div style="overflow-x:auto" id="mtx"></div></div><div class="card"><h2>All pairs</h2><div class="r"><span class="m sm">Filter</span><span id="pfs" class="r"></span><button class="s" onclick="pf=new Set();rp_()">All</button><select id="psort" onchange="rp_()"><option value="best">Best first</option><option value="worst">Worst first</option><option value="person">By person</option></select><button class="s" onclick="$$('details.pc').forEach(d=>d.open=true)">Expand</button><button class="s" onclick="$$('details.pc').forEach(d=>d.open=false)">Collapse</button></div><div id="pairs"></div></div>`;
 o.innerHTML=h;if(r.faces.length>1){rmt();rpf();rp_()}o.scrollIntoView({behavior:'smooth'});
}
function profileCard(f){
 const a=f.attrs,rk=f.ranking,top=rk.slice(0,3),low=rk.length>3?rk[rk.length-1]:null;
 return `<div class="fp" id="face-${f.id}" style="--c:${f.color}"><img src="${f.thumb}"><div class="fb"><b>Person ${f.id+1}</b> <span class="bd">group ${f.cluster+1}</span><div class="m sm">${esc(f.source)} · found by ${f.det.map(esc).join(', ')} · conf ${f.conf} · box ${f.box[2]}×${f.box[3]}px · ${f.quality} (sharp ${f.sharp}) · models: ${f.models.map(esc).join(', ')}</div>${a?`<div class="sm">Age ~${a.age} · ${esc(a.gender)}${a.gender_conf!=null?' ('+a.gender_conf+'%)':''} · emotion ${esc(a.emotion)} <span class="m">(${a.emotions.map(e=>esc(e[0])+' '+e[1]+'%').join(', ')})</span></div>`:''}<div class="sm">Skin ${chip(f.colors.skin)} · Lips ${chip(f.colors.lips)} · Hair ${chip(f.colors.hair)}</div>${top.map(([j,s])=>bar('closest '+nm(j),s)).join('')}${low?bar('least '+nm(low[0]),low[1]):''}<p class="sm m" style="margin:6px 0 0">${esc(f.profile)}</p></div></div>`;
}
function mtxTable(M){const n=M.length;return `<table class="mx"><tr><th></th>${M.map((_,i)=>`<th>${nm(i)}</th>`).join('')}</tr>${M.map((row,i)=>`<tr><th>${nm(i)}</th>${row.map((v,j)=>v==null?'<td style="background:#555">–</td>':`<td style="background:${heat(v)}" onclick="op(${i},${j})">${Math.round(v*100)}</td>`).join('')}</tr>`).join('')}</table>`}
function rmt(){const keys=['ensemble',...last.models.filter(m=>last.matrices[m])];$('#mtabs').innerHTML=keys.map(k=>`<button class="${k===mtab?'on':''}" onclick="mtab='${k}';rmt()">${k==='ensemble'?'Ensemble':esc(k)}</button>`).join('');$('#mtx').innerHTML=mtxTable(mtab==='ensemble'?last.matrix:last.matrices[mtab])}
function rpf(){$('#pfs').innerHTML=last.faces.map(f=>`<button class="s fc ${pf.has(f.id)?'on':''}" onclick="tp(${f.id})">${nm(f.id)}</button>`).join('')}
function tp(i){pf.has(i)?pf.delete(i):pf.add(i);rpf();rp_()}
function rp_(){let ps=last.pairs.filter(p=>!pf.size||pf.has(p.i)||pf.has(p.j));const s=$('#psort')?.value||'best';ps=[...ps].sort(s==='best'?(a,b)=>b.score-a.score:s==='worst'?(a,b)=>a.score-b.score:(a,b)=>a.i-b.i||a.j-b.j);$('#pairs').innerHTML=ps.map(pairCard).join('')||'<div class="m">No pairs match.</div>'}
function pairCard(p){const F=last.faces,a=F[p.i],b=F[p.j];const mr=Object.entries(p.models).map(([m,v])=>`<tr><td>${esc(m)}</td><td>${pc(v.score)}</td><td>${v.cos}</td><td>${v.dist}</td><td>${v.thr}</td></tr>`).join('');return `<details class="pc" id="pair-${p.i}-${p.j}" open><summary><img src="${a.thumb}"><b>${nm(p.i)} ↔ ${nm(p.j)}</b><img src="${b.thumb}"><span class="b2" style="color:${heat(p.score).replace('36%','62%')}">${pc(p.score)}</span><span class="m">${p.verdict}</span></summary><p class="sm">${esc(p.text)}</p><h3>Per model</h3><div style="overflow-x:auto"><table class="mt"><tr><th>model</th><th>match</th><th>cosine</th><th>distance</th><th>threshold</th></tr>${mr}</table></div><h3>Regions</h3>${Object.entries(p.regions).sort((x,y)=>y[1]-x[1]).map(([k,v])=>bar(k,v)).join('')}<h3>Colours (${nm(p.i)} | ${nm(p.j)})</h3>${Object.entries(p.colors).map(([k,v])=>bar(k,v,`${chip(a.colors[k])} ${chip(b.colors[k])}`)).join('')}</details>`}
function op(i,j){if(i===j)return;const a=Math.min(i,j),b=Math.max(i,j);pf=new Set();rpf();rp_();const d=$('#pair-'+a+'-'+b);if(d){d.open=true;d.scrollIntoView({behavior:'smooth',block:'center'})}}
function download(name,text,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click()}
function fullText(){return [...last.summary,'','PEOPLE',...last.faces.map(f=>f.profile),'','PAIRS',...[...last.pairs].sort((a,b)=>b.score-a.score).map(p=>p.text)].join('\n')}
function ex(k){if(!last)return;if(k==='json'){const c=JSON.parse(JSON.stringify(last));c.previews=[];c.faces.forEach(f=>delete f.thumb);download('face-similarity.json',JSON.stringify(c,null,2),'application/json')}else if(k==='txt')download('face-similarity-report.txt',fullText(),'text/plain');else{const mx=(t,M)=>[t,['',...M.map((_,i)=>nm(i))].join(','),...M.map((r,i)=>[nm(i),...r.map(v=>v??'')].join(','))].join('\n');const mk=last.models.filter(m=>last.matrices[m]),regs=Object.keys(last.pairs[0]?.regions||{}),cols=Object.keys(last.pairs[0]?.colors||{});const pr=['pair,score,verdict,'+mk.join(',')+','+regs.join(',')+','+cols.map(c=>c+'_colour').join(','),...last.pairs.map(p=>[nm(p.i)+'-'+nm(p.j),p.score,p.verdict,...mk.map(m=>p.models[m]?.score??''),...regs.map(r=>p.regions[r]),...cols.map(c=>p.colors[c]??'')].join(','))].join('\n');download('face-similarity.csv',[mx('ENSEMBLE',last.matrix),...mk.map(m=>mx(m,last.matrices[m])),'PAIRS',pr].join('\n\n'),'text/csv')}}
function cp(){navigator.clipboard.writeText(fullText()).then(()=>toast('Copied'),()=>toast('Copy failed'))}
const vd=$('#vd'),ipm=$('#ipm'),ov=$('#ov');let st=null,tr=null,ipt=null,zv=1,au=false,bs=false,atT=null,to=false,mi=false,cr_=null;
async function rc(sel){const d=(await navigator.mediaDevices.enumerateDevices()).filter(x=>x.kind==='videoinput');$('#cm').innerHTML=d.map((x,i)=>`<option value="${x.deviceId}" ${x.deviceId===sel?'selected':''}>${esc(x.label||'Camera '+(i+1))}</option>`).join('')}
async function sc(){sp();try{const id=$('#cm').value;st=await navigator.mediaDevices.getUserMedia({video:id?{deviceId:{exact:id},width:{ideal:1280}}:{facingMode:'user',width:{ideal:1280}}});tr=st.getVideoTracks()[0];vd.srcObject=st;vd.hidden=false;ipm.hidden=true;await rc(tr.getSettings().deviceId);toast('Camera on')}catch(e){toast('Camera error: '+e.message)}}
function sp(){clearInterval(ipt);if(st)st.getTracks().forEach(t=>t.stop());st=tr=null;vd.hidden=true;ipm.hidden=true;sa(false);ov.getContext('2d').clearRect(0,0,ov.width,ov.height)}
async function tc(){const c=tr?.getCapabilities?.()||{};if(!c.torch)return toast('Torch unsupported');to=!to;await tr.applyConstraints({advanced:[{torch:to}]})}
async function sz(v){zv=+v;const c=tr?.getCapabilities?.()||{};if(c.zoom){await tr.applyConstraints({advanced:[{zoom:c.zoom.min+(c.zoom.max-c.zoom.min)*(v-1)/4}]});zv=1}}
function si(){sp();const u=$('#ip').value.trim();if(!u)return;ipm.hidden=false;toast('Connecting…');const t=async()=>{const r=await post('/api/ipcam',{url:u});if(r.error){toast(r.error);clearInterval(ipt);return}ipm.src=r.image};t();ipt=setInterval(t,1500)}
function src(){if(!ipm.hidden&&ipm.naturalWidth)return{el:ipm,w:ipm.naturalWidth,h:ipm.naturalHeight};if(!vd.hidden&&vd.videoWidth)return{el:vd,w:vd.videoWidth,h:vd.videoHeight};return null}
function grab(max=640){const s=src();if(!s)return null;const sw=s.w/zv,sh=s.h/zv,sx=(s.w-sw)/2,sy=(s.h-sh)/2,k=Math.min(1,max/sw),c=document.createElement('canvas');c.width=Math.round(sw*k);c.height=Math.round(sh*k);c.getContext('2d').drawImage(s.el,sx,sy,sw,sh,0,0,c.width,c.height);cr_={sx,sy,sw,sh,nw:s.w,nh:s.h};return c.toDataURL('image/jpeg',.85)}
const body=x=>({image:x,models:cfg.models,detectors:cfg.detectors});
async function cr(){const f=grab();if(!f)return toast('Start camera first');const r=await post('/api/reference',body(f));if(r.error)return toast(r.error);dr_(r.refs);toast(r.added?`Added ${r.added} ref(s)`:'No face')}
function dr_(a){$('#rf').innerHTML=a.map((t,i)=>`<div><img src="${t}" title="R${i+1}"></div>`).join('')}
async function clr(){const r=await post('/api/reference/clear',{});dr_(r.refs)}
function drawBoxes(r){ov.width=cr_.nw;ov.height=cr_.nh;const x=ov.getContext('2d'),k=cr_.sw/r.w,lw=Math.max(2,cr_.nw/200);x.lineWidth=lw;x.font=`bold ${Math.round(cr_.nw/38)}px system-ui`;r.faces.forEach(f=>{let[bx,by,bw,bh]=f.box;bx=cr_.sx+bx*k;by=cr_.sy+by*k;bw*=k;bh*=k;if(mi&&!vd.hidden)bx=cr_.nw-bx-bw;const s=f.score,c=s==null?'#8f9bb8':s>=.65?'#3ddc97':s>=.5?'#7c9cff':s>=.35?'#ffc857':'#ff6b81';x.strokeStyle=c;x.fillStyle=c;x.strokeRect(bx,by,bw,bh);x.fillText(s==null?'?':`R${f.ref+1} ${Math.round(s*100)}%`,bx,Math.max(14,by-6))})}
async function tick(){if(!au)return;if(!bs){const f=grab();if(f){bs=true;try{const r=await post('/api/live',body(f));if(r.error)toast(r.error);else{drawBoxes(r);$('#lr').innerHTML='<ul>'+(r.faces.map((f,i)=>`<li>Face ${i+1} <span class="m sm">(${f.det.map(esc).join(', ')})</span>: ${f.score==null?'<span class="m">capture ref to compare</span>':`<b>${Math.round(f.score*100)}%</b> with R${f.ref+1} · ${f.verdict}`}</li>`).join('')||'<li class="m">No face</li>')+'</ul>'}}catch(e){}bs=false}}atT=setTimeout(tick,+$('#iv').value)}
function sa(v){au=v;clearTimeout(atT);$('#ab').textContent=v?'⏸ Stop auto':'▶ Auto compare';if(v)tick()}
function ta(){if(!src())return toast('Start camera first');sa(!au)}
async function sn(){const f=grab(1280);if(!f)return toast('Start camera first');const b=await (await fetch(f)).blob();addFiles([new File([b],`snapshot-${Date.now()}.jpg`,{type:'image/jpeg'})]);tb('analyze');toast('Snapshot added')}
init();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the single-file SPA."""
    return HTML


# ═══════════════════════════════════════════════════════════════════════════
# STARTUP
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Parse CLI args and run the ASGI server."""
    global DEFAULT_DETECTORS
    import argparse
    ap = argparse.ArgumentParser(description="Face Similarity Lab")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    ap.add_argument("--detectors", default=os.getenv("FACE_DETECTORS", "retinaface"))
    ap.add_argument("--log-level", default="info",
                    choices=["critical", "error", "warning", "info", "debug", "trace"])
    ap.add_argument("--no-banner", action="store_true")
    a = ap.parse_args()
    DEFAULT_DETECTORS = rd(a.detectors)
    if not a.no_banner:
        print(f"\033[92m➜ http://localhost:{a.port}\033[0m", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level)


if __name__ == "__main__":
    main()
