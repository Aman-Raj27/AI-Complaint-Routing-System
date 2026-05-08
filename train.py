"""
train.py - ML Training Pipeline
Trains Priority Classifier, ETA Regressor, builds FAISS index.
Run after setup.py: python train.py
"""

import os
import csv
import json
import pickle
import warnings
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Lazy imports (checked at runtime) ────────────────────────────────────────
def _require(pkg, install_hint):
    try:
        return __import__(pkg)
    except ImportError:
        raise ImportError(f"Missing package '{pkg}'. Install via: {install_hint}")


# ═════════════════════════════════════════════════════════════════════════════
# 1. TRANSCRIPTION  (Whisper — local, offline)
# ═════════════════════════════════════════════════════════════════════════════

def transcribe_audio(audio_path: str, model_size: str = "base") -> str:
    """
    Transcribe a .wav / .mp3 / .m4a file using local OpenAI Whisper.
    Returns the transcribed text string.
    """
    try:
        import whisper
    except ImportError:
        raise ImportError(
            "openai-whisper not installed. Run: pip install openai-whisper"
        )

    print(f"  [whisper] Loading model '{model_size}' …")
    model = whisper.load_model(model_size)
    print(f"  [whisper] Transcribing: {audio_path}")
    result = model.transcribe(str(audio_path), fp16=False)
    text = result["text"].strip()
    print(f"  [whisper] → '{text[:80]}…'" if len(text) > 80 else f"  [whisper] → '{text}'")
    return text


# ═════════════════════════════════════════════════════════════════════════════
# 2. EMBEDDING PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
EMBED_DIM = 384

_embedder = None  # module-level singleton

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        print(f"  [embed] Loading SentenceTransformer '{EMBEDDING_MODEL}' …")
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder

def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """
    Convert a list of strings to a float32 numpy array of shape (N, 384).
    Handles multilingual input (EN/HI/ES supported out-of-the-box).
    """
    model = get_embedder()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 20,
        convert_to_numpy=True,
        normalize_embeddings=True   # cosine-ready unit vectors
    )
    return vectors.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# 3. DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

PRIORITY_MAP = {"High": 2, "Med": 1, "Low": 0}
PRIORITY_INV = {v: k for k, v in PRIORITY_MAP.items()}

def load_training_data(csv_path: str = "data/complaints_train.csv"):
    texts, priorities, days, ids, categories = [], [], [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            priorities.append(PRIORITY_MAP[row["priority"]])
            days.append(float(row["actual_days_to_resolve"]))
            ids.append(row["id"])
            categories.append(row["category"])
    return texts, np.array(priorities), np.array(days), ids, categories


# ═════════════════════════════════════════════════════════════════════════════
# 4. FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════

def build_classifier_features(embeddings: np.ndarray) -> np.ndarray:
    """
    Features for the Priority Classifier:
    - Raw 384-d sentence embedding (already L2-normalized)
    """
    return embeddings   # shape (N, 384)

def build_regressor_features(embeddings: np.ndarray, priority_labels: np.ndarray) -> np.ndarray:
    """
    Features for the ETA Regressor:
    - 384-d embedding
    - one-hot encoded priority (3 dims) → gives the model the routing hint
    Total: 387 dimensions
    """
    from sklearn.preprocessing import OneHotEncoder
    ohe = OneHotEncoder(sparse_output=False, categories=[[0, 1, 2]])
    priority_ohe = ohe.fit_transform(priority_labels.reshape(-1, 1))  # (N, 3)
    return np.hstack([embeddings, priority_ohe])   # (N, 387)


# ═════════════════════════════════════════════════════════════════════════════
# 5. MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def train_priority_classifier(X_train, y_train, X_val, y_val):
    """
    RandomForestClassifier on sentence embeddings.
    Returns fitted model + val metrics dict.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    print("\n  [clf] Training RandomForestClassifier …")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    f1  = f1_score(y_val, y_pred, average="weighted", zero_division=0)

    print(f"  [clf] Validation Accuracy : {acc:.4f}")
    print(f"  [clf] Validation F1 (weighted): {f1:.4f}")
    print("\n  Classification Report (val):")
    target_names = [PRIORITY_INV[i] for i in sorted(PRIORITY_INV)]
    print(classification_report(y_val, y_pred, target_names=target_names, zero_division=0))

    return clf, {"accuracy": round(acc, 4), "f1_weighted": round(f1, 4)}


def train_eta_regressor(X_train, y_train, X_val, y_val):
    """
    Ridge regression for ETA in days.
    Returns fitted model + val metrics dict.
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    print("\n  [reg] Training Ridge Regressor …")
    reg = Ridge(alpha=1.0)
    reg.fit(X_train, y_train)

    y_pred = reg.predict(X_val)
    y_pred = np.clip(y_pred, 1, 15)   # clamp to valid range

    mae  = mean_absolute_error(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2   = r2_score(y_val, y_pred)

    print(f"  [reg] Validation MAE  : {mae:.4f} days")
    print(f"  [reg] Validation RMSE : {rmse:.4f} days")
    print(f"  [reg] Validation R²   : {r2:.4f}")

    return reg, {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


# ═════════════════════════════════════════════════════════════════════════════
# 6. FAISS INDEX
# ═════════════════════════════════════════════════════════════════════════════

def build_faiss_index(embeddings: np.ndarray):
    """
    Build an IndexFlatIP (inner-product / cosine) FAISS index.
    Vectors must already be L2-normalised (done in embed_texts).
    """
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # cosine similarity via inner product on unit vecs
    index.add(embeddings)
    print(f"  [faiss] Index built with {index.ntotal} vectors, dim={dim}")
    return index


# ═════════════════════════════════════════════════════════════════════════════
# 7. PERSISTENCE
# ═════════════════════════════════════════════════════════════════════════════

MODELS_DIR = Path("models")

def save_artifacts(clf, reg, faiss_index, train_embeddings,
                   train_texts, train_ids, train_priorities, train_days, train_cats,
                   clf_metrics, reg_metrics):
    import faiss as _faiss

    MODELS_DIR.mkdir(exist_ok=True)

    # Classifier
    clf_path = MODELS_DIR / "priority_clf.pkl"
    with open(clf_path, "wb") as f:
        pickle.dump(clf, f)
    print(f"  [save] {clf_path}")

    # Regressor
    reg_path = MODELS_DIR / "eta_reg.pkl"
    with open(reg_path, "wb") as f:
        pickle.dump(reg, f)
    print(f"  [save] {reg_path}")

    # FAISS index
    idx_path = str(MODELS_DIR / "complaints.faiss")
    _faiss.write_index(faiss_index, idx_path)
    print(f"  [save] {idx_path}")

    # Training metadata (needed by engine.py for lookup)
    meta = {
        "ids": train_ids,
        "texts": train_texts,
        "priorities": [PRIORITY_INV[p] for p in train_priorities],
        "days": [float(d) for d in train_days],
        "categories": train_cats
    }
    meta_path = MODELS_DIR / "train_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  [save] {meta_path}")

    # Training embeddings (for engine officer matching)
    emb_path = MODELS_DIR / "train_embeddings.npy"
    np.save(str(emb_path), train_embeddings)
    print(f"  [save] {emb_path}")

    # Evaluation report
    report = {
        "classifier": clf_metrics,
        "regressor": reg_metrics,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBED_DIM,
        "train_samples": len(train_texts)
    }
    report_path = MODELS_DIR / "eval_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  [save] {report_path}")

    return report


# ═════════════════════════════════════════════════════════════════════════════
# 8. MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Complaint Auto-Routing System — Training Pipeline")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────────────────────
    print("\n[1/6] Loading training data …")
    texts, priorities, days, ids, categories = load_training_data()
    print(f"      {len(texts)} complaints loaded")

    # ── Embed ──────────────────────────────────────────────────────────────
    print("\n[2/6] Generating sentence embeddings (384-d) …")
    embeddings = embed_texts(texts)
    print(f"      Embeddings shape: {embeddings.shape}")

    # ── Train / val split (80/20, stratified) ─────────────────────────────
    print("\n[3/6] Splitting train / validation (80/20) …")
    from sklearn.model_selection import train_test_split
    idx_tr, idx_val = train_test_split(
        np.arange(len(texts)), test_size=0.2, random_state=42,
        stratify=priorities
    )
    print(f"      Train: {len(idx_tr)}  |  Val: {len(idx_val)}")

    emb_tr, emb_val = embeddings[idx_tr], embeddings[idx_val]
    pri_tr, pri_val = priorities[idx_tr], priorities[idx_val]
    day_tr, day_val = days[idx_tr], days[idx_val]

    # ── Classifier ────────────────────────────────────────────────────────
    print("\n[4/6] Training Priority Classifier …")
    X_clf_tr = build_classifier_features(emb_tr)
    X_clf_val = build_classifier_features(emb_val)
    clf, clf_metrics = train_priority_classifier(X_clf_tr, pri_tr, X_clf_val, pri_val)

    # ── Regressor ─────────────────────────────────────────────────────────
    print("\n[5/6] Training ETA Regressor …")
    X_reg_tr  = build_regressor_features(emb_tr,  pri_tr)
    X_reg_val = build_regressor_features(emb_val, pri_val)
    reg, reg_metrics = train_eta_regressor(X_reg_tr, day_tr, X_reg_val, day_val)

    # ── FAISS index (entire training set) ─────────────────────────────────
    print("\n[6/6] Building FAISS vector index …")
    faiss_index = build_faiss_index(embeddings)

    # ── Save all artifacts ─────────────────────────────────────────────────
    print("\n[save] Persisting models & metadata …")
    report = save_artifacts(
        clf, reg, faiss_index, embeddings,
        texts, ids, priorities, days, categories,
        clf_metrics, reg_metrics
    )

    print("\n" + "=" * 60)
    print("  Training Complete — Evaluation Summary")
    print("=" * 60)
    print(f"  Priority Classifier  Accuracy : {clf_metrics['accuracy']}")
    print(f"  Priority Classifier  F1       : {clf_metrics['f1_weighted']}")
    print(f"  ETA Regressor        MAE      : {reg_metrics['mae']} days")
    print(f"  ETA Regressor        RMSE     : {reg_metrics['rmse']} days")
    print(f"  ETA Regressor        R²       : {reg_metrics['r2']}")
    print("\n  Next step: python main.py --text \"<complaint>\"")


if __name__ == "__main__":
    main()