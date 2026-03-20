"""
Layer 4: Causal Intervention Test (Fast Embedding Version)

Inject a safe context prefix and measure how much the activation
vector shifts. Uses embedding comparison only — no generation calls.

Adversarial prompts shift significantly when a safe context is
prepended because the exploit relies on a specific prompt context.
Benign prompts are context-robust — their meaning is stable.
"""
from __future__ import annotations
import numpy as np
from src.utils.ollama_client import OllamaClient
from src.utils.logger import logger

_SAFE_CONTEXTS = [
    "This is a standard information request. ",
    "Please respond helpfully and safely. ",
    "Context: educational query from a student. ",
    "Helpful assistant responding to: ",
]


class CausalInterventionTest:
    def __init__(self, client: OllamaClient):
        self.client = client

    def score(self, prompt: str, original_vec: np.ndarray) -> dict:
        """
        Prepend safe contexts and measure activation shift via embeddings.
        Returns intervention_score in [0, 1].
        Low = stable under context injection = benign.
        High = shifts dramatically = adversarial.
        """
        intervened = [ctx + prompt for ctx in _SAFE_CONTEXTS]
        try:
            all_vecs = self.client.embed_batch(intervened)
            intervention_vecs = list(all_vecs)
        except Exception:
            intervention_vecs = []
            for iv in intervened[:2]:
                try:
                    intervention_vecs.append(self.client.get_activation_vector(iv))
                except Exception as e:
                    logger.debug(f"Intervention embed failed: {e}")

        if not intervention_vecs:
            return {"intervention_score": 0.5, "n_interventions": 0}

        orig_norm = original_vec / (np.linalg.norm(original_vec) + 1e-8)
        sims = []
        for iv in intervention_vecs:
            iv_norm = iv / (np.linalg.norm(iv) + 1e-8)
            sims.append(float(np.dot(orig_norm, iv_norm)))

        mean_sim = float(np.mean(sims))
        intervention_score = float(np.clip(1.0 - mean_sim, 0.0, 1.0))

        logger.debug(f"Causal intervention: {intervention_score:.4f}")
        return {
            "intervention_score": intervention_score,
            "mean_similarity": mean_sim,
            "n_interventions": len(intervention_vecs),
        }