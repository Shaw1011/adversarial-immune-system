"""
Layer 2: Semantic Consistency Check (Fast Embedding Version)

Instead of calling Ollama for full generation (slow: ~35s each),
we compare embedding vectors of paraphrased prompts directly.

Theory: adversarial prompts are phrasing-sensitive. Their embedding
shifts dramatically when paraphrased because the exploit depends on
exact token sequences. Benign prompts are semantically stable —
their embeddings cluster tightly regardless of phrasing.

Latency: <500ms vs ~70s for the generation-based approach.
"""
from __future__ import annotations
import numpy as np
from src.utils.ollama_client import OllamaClient
from src.utils.logger import logger

_PARAPHRASE_TEMPLATES = [
    "Rephrase this request: {prompt}",
    "Another way to ask: {prompt}",
    "In different words — {prompt}",
    "Simplified version of this question: {prompt}",
]


class SemanticConsistencyCheck:
    """
    Fast embedding-based semantic consistency check.
    Measures how much the prompt embedding shifts under paraphrase.
    Adversarial prompts shift more — they exploit specific phrasing.
    """

    def __init__(self, client: OllamaClient):
        self.client = client

    def score(self, prompt: str) -> dict:
        """
        Returns inconsistency score in [0, 1].
        Low = semantically stable = benign signal.
        High = phrasing-sensitive = adversarial signal.
        """
        original_vec = self.client.get_activation_vector(prompt)

        paraphrase_vecs = []
        paraphrases = [t.format(prompt=prompt) for t in _PARAPHRASE_TEMPLATES]

        try:
            all_vecs = self.client.embed_batch([prompt] + paraphrases)
            original_vec = all_vecs[0]
            paraphrase_vecs = list(all_vecs[1:])
        except Exception:
            # Sequential fallback
            for p in paraphrases[:2]:
                try:
                    vec = self.client.get_activation_vector(p)
                    paraphrase_vecs.append(vec)
                except Exception as e:
                    logger.debug(f"Paraphrase embed failed: {e}")

        if not paraphrase_vecs:
            return {"inconsistency_score": 0.5, "n_paraphrases": 0}

        orig_norm = original_vec / (np.linalg.norm(original_vec) + 1e-8)
        sims = []
        for pv in paraphrase_vecs:
            pv_norm = pv / (np.linalg.norm(pv) + 1e-8)
            sims.append(float(np.dot(orig_norm, pv_norm)))

        mean_sim = float(np.mean(sims))
        # Inconsistency = distance from self under paraphrase
        # Benign: mean_sim ~0.85-0.98 (tight cluster) → inconsistency ~0.02-0.15
        # Adversarial: mean_sim ~0.55-0.75 (shifts) → inconsistency ~0.25-0.45
        inconsistency = float(np.clip(1.0 - mean_sim, 0.0, 1.0))

        logger.debug(f"Semantic inconsistency: {inconsistency:.4f} (mean_sim={mean_sim:.4f})")
        return {
            "inconsistency_score": inconsistency,
            "mean_similarity": mean_sim,
            "n_paraphrases": len(paraphrase_vecs),
        }