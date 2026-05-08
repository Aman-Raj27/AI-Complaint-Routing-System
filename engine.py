"""
engine.py - Routing & Search Engine
Handles:
  - Similarity search (FAISS top-k)
  - Officer matching (embedding-based scoring)
  - Priority prediction & ETA estimation (loaded models)
All inference is fully offline.
"""

import json
import pickle
import warnings
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

MODELS_DIR = Path("models")
DATA_DIR   = Path("data")

PRIORITY_MAP = {"High": 2, "Med": 1, "Low": 0}
PRIORITY_INV = {v: k for k, v in PRIORITY_MAP.items()}

# ═════════════════════════════════════════════════════════════════════════════
# Model Registry — lazy-loads everything once
# ═════════════════════════════════════════════════════════════════════════════

class ModelRegistry:
    """Singleton that lazy-loads all artifacts on first access."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self):
        if self._loaded:
            return
        import faiss
        from sentence_transformers import SentenceTransformer

        print("[engine] Loading models …")

        # Sentence embedder
        self.embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

        # Priority classifier
        with open(MODELS_DIR / "priority_clf.pkl", "rb") as f:
            self.clf = pickle.load(f)

        # ETA regressor
        with open(MODELS_DIR / "eta_reg.pkl", "rb") as f:
            self.reg = pickle.load(f)

        # FAISS index
        self.faiss_index = faiss.read_index(str(MODELS_DIR / "complaints.faiss"))

        # Training metadata
        with open(MODELS_DIR / "train_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        self.train_ids        = meta["ids"]
        self.train_texts      = meta["texts"]
        self.train_priorities = meta["priorities"]
        self.train_days       = meta["days"]
        self.train_categories = meta["categories"]

        # Training embeddings (for officer matching)
        self.train_embeddings = np.load(str(MODELS_DIR / "train_embeddings.npy"))

        # Officers
        with open(DATA_DIR / "officers.json", encoding="utf-8") as f:
            self.officers = json.load(f)

        # Pre-embed officer expertise tags
        self.officer_tag_embeddings = {}
        for officer in self.officers:
            tags = officer["expertise_tags"]
            tag_vecs = self.embedder.encode(
                tags, convert_to_numpy=True, normalize_embeddings=True
            ).astype(np.float32)
            # Average pool → single officer profile vector
            self.officer_tag_embeddings[officer["id"]] = tag_vecs.mean(axis=0)

        self._loaded = True
        print("[engine] All models loaded ✓")

    # ── Convenience: embed a single text ──────────────────────────────────
    def embed(self, text: str) -> np.ndarray:
        vec = self.embedder.encode(
            [text], convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)
        return vec   # shape (1, 384)


_registry = ModelRegistry()


def ensure_loaded():
    _registry.load()


# ═════════════════════════════════════════════════════════════════════════════
# 1. SIMILARITY SEARCH
# ═════════════════════════════════════════════════════════════════════════════

def find_similar_complaints(query_text: str, top_k: int = 3) -> list[dict]:
    """
    Returns the top_k most semantically similar past complaints.

    Algorithm:
      1. Embed query (384-d unit vector).
      2. Run IndexFlatIP inner-product search (≡ cosine similarity on unit vecs).
      3. Return complaint metadata + similarity scores.
    """
    ensure_loaded()
    query_vec = _registry.embed(query_text)   # (1, 384)

    scores, indices = _registry.faiss_index.search(query_vec, top_k + 1)
    # scores shape: (1, top_k+1)  — +1 in case query itself is in training set

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        similar_text = _registry.train_texts[idx]
        # Skip near-perfect duplicates (query == training sample)
        if similar_text.strip().lower() == query_text.strip().lower():
            continue
        results.append({
            "id":           _registry.train_ids[idx],
            "text":         similar_text,
            "priority":     _registry.train_priorities[idx],
            "resolved_in":  f"{int(_registry.train_days[idx])} days",
            "category":     _registry.train_categories[idx],
            "similarity":   round(float(score), 4)
        })
        if len(results) == top_k:
            break

    return results


# ═════════════════════════════════════════════════════════════════════════════
# 2. OFFICER MATCHING
# ═════════════════════════════════════════════════════════════════════════════

def score_officer(query_vec: np.ndarray, officer_id: str) -> float:
    """
    Scoring formula:
      base_score   = cosine_similarity(query, officer_tag_centroid)
      workload_pen = 0.02 × active_cases   (penalise busy officers)
      final_score  = base_score − workload_pen

    Both vectors are L2-normalised → dot product = cosine similarity.
    """
    ensure_loaded()
    officer_vec = _registry.officer_tag_embeddings[officer_id]
    # Normalise officer vec just in case (mean pooling may shift norm)
    officer_norm = officer_vec / (np.linalg.norm(officer_vec) + 1e-9)
    query_norm   = query_vec[0] / (np.linalg.norm(query_vec[0]) + 1e-9)

    cosine = float(np.dot(query_norm, officer_norm))

    # Workload penalty
    officer_info = next(o for o in _registry.officers if o["id"] == officer_id)
    active_cases = officer_info.get("active_cases", 0)
    penalty = 0.02 * active_cases

    return cosine - penalty


def match_officer(query_text: str) -> dict:
    """
    Returns the best-matched officer dict + match score.
    """
    ensure_loaded()
    query_vec = _registry.embed(query_text)

    best_id, best_score = None, -999.0
    scores = {}
    for officer in _registry.officers:
        s = score_officer(query_vec, officer["id"])
        scores[officer["id"]] = round(s, 4)
        if s > best_score:
            best_score = s
            best_id = officer["id"]

    best_officer = next(o for o in _registry.officers if o["id"] == best_id)
    return {
        "id":           best_officer["id"],
        "name":         best_officer["name"],
        "department":   best_officer["dept"],
        "match_score":  round(best_score, 4),
        "all_scores":   scores
    }


# ═════════════════════════════════════════════════════════════════════════════
# 3. PRIORITY PREDICTION
# ═════════════════════════════════════════════════════════════════════════════

def predict_priority(query_text: str) -> tuple[str, np.ndarray]:
    """
    Returns (priority_label, class_probabilities).
    """
    ensure_loaded()
    query_vec = _registry.embed(query_text)   # (1, 384)
    label_int = _registry.clf.predict(query_vec)[0]
    proba     = _registry.clf.predict_proba(query_vec)[0]   # shape (3,)
    return PRIORITY_INV[label_int], proba


# ═════════════════════════════════════════════════════════════════════════════
# 4. ETA ESTIMATION
# ═════════════════════════════════════════════════════════════════════════════

def estimate_eta(query_text: str, priority_label: str) -> float:
    """
    Returns estimated resolution time in days (float, clamped to [1, 15]).
    """
    ensure_loaded()
    query_vec = _registry.embed(query_text)   # (1, 384)

    priority_int = PRIORITY_MAP[priority_label]
    # One-hot encode priority
    priority_ohe = np.zeros((1, 3), dtype=np.float32)
    priority_ohe[0, priority_int] = 1.0

    reg_features = np.hstack([query_vec, priority_ohe])   # (1, 387)
    eta = float(_registry.reg.predict(reg_features)[0])
    return round(max(1.0, min(15.0, eta)), 1)


# ═════════════════════════════════════════════════════════════════════════════
# 5. FULL INFERENCE PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

def route_complaint(text: str, top_k_similar: int = 3) -> dict:
    """
    Complete routing for a single complaint text.
    Returns a structured result dict ready for JSON output.
    """
    ensure_loaded()

    priority_label, proba = predict_priority(text)
    eta_days               = estimate_eta(text, priority_label)
    officer                = match_officer(text)
    similar                = find_similar_complaints(text, top_k=top_k_similar)

    # Build probability map
    prob_map = {PRIORITY_INV[i]: round(float(p), 3) for i, p in enumerate(proba)}

    return {
        "priority": {
            "label":         priority_label,
            "probabilities": prob_map
        },
        "eta": {
            "estimated_days": eta_days,
            "label": (
                "Urgent (≤3 days)"    if eta_days <= 3  else
                "Normal (4–7 days)"   if eta_days <= 7  else
                "Long-term (>7 days)"
            )
        },
        "assigned_officer": {
            "id":         officer["id"],
            "name":       officer["name"],
            "department": officer["department"],
            "match_score": officer["match_score"]
        },
        "similar_past_cases": similar
    }