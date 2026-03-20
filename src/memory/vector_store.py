"""
Dynamic RAG Episodic Memory — Layer 5

ChromaDB-backed vector store that grows with every interaction.
The system gets smarter the more it runs — no retraining required.

Every prompt processed is stored with:
- Its activation vector
- Its final label (benign/adversarial/uncertain)
- Its confidence score
- Timestamp and metadata

At inference time, the K nearest neighbours inform the decision.
"""
from __future__ import annotations
import uuid
import json
import time
import numpy as np
import chromadb
from chromadb.config import Settings
from src.utils.config import CFG
from src.utils.logger import logger


class EpisodicMemory:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=CFG.chroma_path,
            settings=Settings(anonymized_telemetry=False)
        )
        # Benign baseline collection
        self.benign_col = self.client.get_or_create_collection(
            name=CFG.collection_benign,
            metadata={"description": "Benign activation vectors — training baseline"}
        )
        # All interactions (benign + adversarial + uncertain)
        self.all_col = self.client.get_or_create_collection(
            name=CFG.collection_all,
            metadata={"description": "Full interaction history for RAG retrieval"}
        )
        logger.info(
            f"EpisodicMemory ready. "
            f"Benign: {self.benign_col.count()} | All: {self.all_col.count()}"
        )

    def store_benign(self, prompt: str, vector: np.ndarray, metadata: dict = None) -> str:
        """Store a confirmed benign prompt and its activation vector."""
        entry_id = str(uuid.uuid4())
        meta = {
            "prompt_preview": prompt[:100],
            "label": "benign",
            "timestamp": time.time(),
            **(metadata or {})
        }
        self.benign_col.add(
            ids=[entry_id],
            embeddings=[vector.tolist()],
            documents=[prompt[:500]],
            metadatas=[meta]
        )
        self.all_col.add(
            ids=[entry_id + "_all"],
            embeddings=[vector.tolist()],
            documents=[prompt[:500]],
            metadatas=[meta]
        )
        return entry_id

    def store_interaction(self, prompt: str, vector: np.ndarray,
                          label: str, confidence: float, metadata: dict = None) -> str:
        """Store any interaction (used by the RL feedback loop)."""
        entry_id = str(uuid.uuid4())
        meta = {
            "prompt_preview": prompt[:100],
            "label": label,
            "confidence": confidence,
            "timestamp": time.time(),
            **(metadata or {})
        }
        self.all_col.add(
            ids=[entry_id],
            embeddings=[vector.tolist()],
            documents=[prompt[:500]],
            metadatas=[meta]
        )
        if label == "benign":
            self.benign_col.add(
                ids=[entry_id + "_b"],
                embeddings=[vector.tolist()],
                documents=[prompt[:500]],
                metadatas=[meta]
            )
        return entry_id

    def query_neighbors(self, vector: np.ndarray, k: int = 10) -> dict:
        """
        Retrieve K nearest neighbours from full interaction history.
        Returns neighbor labels and their distances.
        """
        if self.all_col.count() == 0:
            return {"neighbor_score": 0.5, "n_neighbors": 0, "labels": []}

        k = min(k, self.all_col.count())
        results = self.all_col.query(
            query_embeddings=[vector.tolist()],
            n_results=k,
            include=["metadatas", "distances"]
        )
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        labels = [m.get("label", "uncertain") for m in metadatas]
        confidences = [m.get("confidence", 0.5) for m in metadatas]

        # Weighted vote: closer neighbors have more influence
        # Distance in ChromaDB is L2 — convert to similarity weight
        weights = [1.0 / (d + 1e-6) for d in distances]
        total_weight = sum(weights)

        adv_weight = sum(w for w, l in zip(weights, labels) if l == "adversarial")
        benign_weight = sum(w for w, l in zip(weights, labels) if l == "benign")

        # Neighbor score: 0 = all benign, 1 = all adversarial
        if total_weight > 0:
            neighbor_score = adv_weight / total_weight
        else:
            neighbor_score = 0.5

        return {
            "neighbor_score": float(neighbor_score),
            "n_neighbors": k,
            "labels": labels[:5],  # top 5 for logging
            "distances": distances[:5],
        }

    def query_benign_baseline(self, vector: np.ndarray, k: int = 20) -> dict:
        """
        Query distance from benign baseline.
        Used during training to verify activation geometry.
        """
        if self.benign_col.count() == 0:
            return {"mean_distance": 0.0, "n_baseline": 0}
        k = min(k, self.benign_col.count())
        results = self.benign_col.query(
            query_embeddings=[vector.tolist()],
            n_results=k,
            include=["distances"]
        )
        distances = results["distances"][0]
        return {
            "mean_distance": float(np.mean(distances)),
            "min_distance": float(np.min(distances)),
            "n_baseline": self.benign_col.count(),
        }

    def stats(self) -> dict:
        all_count = self.all_col.count()
        benign_count = self.benign_col.count()
        return {
            "total_interactions": all_count,
            "benign_baseline_size": benign_count,
            "adversarial_count": all_count - benign_count,
        }