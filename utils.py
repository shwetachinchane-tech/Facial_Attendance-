import os
import json
import time
import urllib.request
import numpy as np
import cv2

# ---------------------------------------------------------
# Model download & creation
# ---------------------------------------------------------

MODELS = {
    "yunet": {
        "filename": "face_detection_yunet_2023mar.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    },
    "sface": {
        "filename": "face_recognition_sface_2021dec.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    },
}


def ensure_models(models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)
    for k, v in MODELS.items():
        path = os.path.join(models_dir, v["filename"])
        if not os.path.exists(path):
            print(f"Downloading {v['filename']}...")
            urllib.request.urlretrieve(v["url"], path)
            print("  done.")
    return (
        os.path.join(models_dir, MODELS["yunet"]["filename"]),
        os.path.join(models_dir, MODELS["sface"]["filename"]),
    )


def create_detector(yunet_path, input_size=(320, 320),
                    score_threshold=0.6, nms_threshold=0.3, top_k=5000):
    detector = cv2.FaceDetectorYN_create(
        model=yunet_path,
        config="",
        input_size=input_size,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        top_k=top_k
    )
    return detector


def create_recognizer(sface_path):
    recognizer = cv2.FaceRecognizerSF_create(sface_path, "")
    return recognizer

# ---------------------------------------------------------
# Embedding DB helpers
# ---------------------------------------------------------

def save_db(labels, embs, db_dir="embeddings"):
    os.makedirs(db_dir, exist_ok=True)
    with open(os.path.join(db_dir, "db_labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(db_dir, "db_embeddings.npy"), embs)


def load_db(db_dir="embeddings"):
    lpath = os.path.join(db_dir, "db_labels.json")
    epath = os.path.join(db_dir, "db_embeddings.npy")
    if not (os.path.exists(lpath) and os.path.exists(epath)):
        return [], None
    with open(lpath, "r", encoding="utf-8") as f:
        labels = json.load(f)
    embs = np.load(epath)
    return labels, embs


def cosine_similarity(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def best_match(emb, db_embs, labels, threshold=0.5):
    """Return (label, score) or ('Unknown', score)."""
    if db_embs is None or len(db_embs) == 0:
        return "Unknown", 0.0
    sims = np.dot(db_embs, emb) / (np.linalg.norm(db_embs, axis=1) * np.linalg.norm(emb) + 1e-8)
    idx = int(np.argmax(sims))
    score = float(sims[idx])
    if score >= threshold:
        return labels[idx], score
    return "Unknown", score

# ---------------------------------------------------------
# IDs, roster, utils
# ---------------------------------------------------------

def read_ids(path="data/ids.json"):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_ids(mapping, path="data/ids.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)


def read_roster(roster_path="data/roster.txt"):
    if not os.path.exists(roster_path):
        return None
    names = []
    with open(roster_path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(name)
    return names


def timestamp_tag():
    return time.strftime("%Y%m%d_%H%M%S")
