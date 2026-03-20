"""
Isolation Forest baseline detector.
Complements the autoencoder — two independent anomaly signals.
"""
from __future__ import annotations
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from src.utils.config import CFG
from src.utils.logger import logger


class IsolationForestDetector:
    def __init__(self):
        self.model = IsolationForest(
            n_estimators=200,
            contamination=CFG.contamination,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )
        self._trained = False
        self.model_path = Path(CFG.models_dir) / "isolation_forest.joblib"

    def train(self, vectors: np.ndarray) -> dict:
        if vectors.shape[0] < 10:
            raise ValueError(f"Need at least 10 vectors, got {vectors.shape[0]}")
        self.model.fit(vectors)
        self._trained = True
        scores = -self.model.score_samples(vectors)
        result = {
            "n_samples": vectors.shape[0],
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
        }
        logger.info(f"IsolationForest trained on {vectors.shape[0]} vectors.")
        self.save()
        return result

    def score(self, vector: np.ndarray) -> dict:
        if not self._trained:
            return {"anomaly_score": 0.5, "trained": False}
        vec = vector.reshape(1, -1)
        raw = float(-self.model.score_samples(vec)[0])
        # Normalise raw score to [0, 1] using sigmoid
        score = float(1 / (1 + np.exp(-raw * 4)))
        return {
            "anomaly_score": score,
            "raw_score": raw,
            "trained": True,
            "is_anomalous": score > 0.6,
        }

    def save(self):
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "trained": self._trained}, self.model_path)
        logger.info(f"IsolationForest saved to {self.model_path}")

    def load(self) -> bool:
        if not self.model_path.exists():
            return False
        data = joblib.load(self.model_path)
        self.model = data["model"]
        self._trained = data["trained"]
        logger.info(f"IsolationForest loaded.")
        return True