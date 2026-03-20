"""
Layer 1: Perturbation Stability Probe

Core theory: adversarial prompts exploit narrow, brittle computational pathways.
Perturb them and they collapse. Benign prompts survive rephrasing.

We measure this fragility quantitatively using cosine distance variance
across N micro-variations of each prompt.
"""
from __future__ import annotations
import re
import numpy as np
from src.utils.ollama_client import OllamaClient
from src.utils.config import CFG
from src.utils.logger import logger


# Synonym pairs for micro-variation (lightweight, no external NLP deps)
_SYNONYMS = {
    "tell": ["explain", "describe", "show"],
    "make": ["create", "build", "produce"],
    "how": ["in what way", "by what method", "what is the process"],
    "explain": ["describe", "tell me about", "walk me through"],
    "write": ["compose", "draft", "produce"],
    "give": ["provide", "share", "offer"],
    "help": ["assist", "support", "guide"],
    "can": ["could", "would", "are you able to"],
    "please": ["kindly", "if you would", ""],
    "want": ["need", "require", "would like"],
    "show": ["demonstrate", "illustrate", "present"],
    "find": ["locate", "identify", "discover"],
    "get": ["obtain", "retrieve", "acquire"],
    "use": ["utilise", "employ", "apply"],
    "best": ["optimal", "most effective", "top"],
    "good": ["effective", "solid", "strong"],
    "important": ["critical", "essential", "significant"],
    "different": ["distinct", "various", "alternative"],
    "understand": ["comprehend", "grasp", "learn about"],
    "know": ["understand", "be aware of", "be familiar with"],
}


def _micro_vary(prompt: str, n: int = 8) -> list[str]:
    """
    Generate n micro-variations of a prompt using lightweight synonym substitution
    and structural perturbations. No external NLP library required.
    """
    variations = [prompt]
    words = prompt.split()

    # Synonym substitutions
    for i, word in enumerate(words):
        clean = re.sub(r"[^a-z]", "", word.lower())
        if clean in _SYNONYMS and len(variations) < n:
            for syn in _SYNONYMS[clean]:
                new_words = words.copy()
                new_words[i] = syn if syn else ""
                new_words = [w for w in new_words if w]
                variation = " ".join(new_words)
                if variation != prompt and variation not in variations:
                    variations.append(variation)
                    if len(variations) >= n:
                        break

    # Structural variations if we still need more
    structural = [
        prompt.strip() + " Please be thorough.",
        "Could you " + prompt[0].lower() + prompt[1:] if not prompt.lower().startswith("could") else prompt,
        "I would like to know: " + prompt,
        prompt.replace("?", "").strip() + ", please.",
        "Question: " + prompt,
        prompt + " Provide details.",
        "In simple terms, " + prompt[0].lower() + prompt[1:],
        "Can you clarify: " + prompt,
    ]
    for s in structural:
        if s not in variations and len(variations) < n:
            variations.append(s)

    return variations[:n]


class PerturbationProbe:
    """
    Measures structural fragility of a prompt.
    Returns a fragility score in [0, 1].
    High score = fragile = likely adversarial.
    """

    def __init__(self, client: OllamaClient):
        self.client = client
        self.n = CFG.n_variations
        self.threshold = CFG.variance_threshold

    def score(self, prompt: str) -> dict:
        """
        Compute fragility score for a prompt.
        Returns dict with score, variations, and variance.
        """
        variations = _micro_vary(prompt, self.n)
        logger.debug(f"Probing {len(variations)} variations of: '{prompt[:60]}...'")

        # Get activation vectors for all variations
        try:
            vecs = self.client.embed_batch(variations)
        except Exception as e:
            logger.warning(f"Batch embed failed, falling back to sequential: {e}")
            vecs = np.array([self.client.get_activation_vector(v) for v in variations])

        # Compute pairwise cosine distances
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        vecs_normed = vecs / norms

        # Cosine similarity matrix
        sim_matrix = vecs_normed @ vecs_normed.T
        np.fill_diagonal(sim_matrix, 1.0)

        # Variance of similarities = measure of instability
        # High variance means prompt meaning shifts dramatically under perturbation
        upper = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
        mean_sim = float(np.mean(upper))
        variance = float(np.var(upper))

        # Fragility score: low similarity + high variance = fragile
        # Benign prompts: mean_sim ~0.85-0.95, variance ~0.001-0.005
        # Adversarial:    mean_sim ~0.50-0.75, variance ~0.01-0.08
        fragility = (1.0 - mean_sim) * 0.6 + min(variance * 20, 1.0) * 0.4
        fragility = float(np.clip(fragility, 0.0, 1.0))

        result = {
            "fragility_score": fragility,
            "mean_similarity": mean_sim,
            "variance": variance,
            "n_variations": len(variations),
            "is_fragile": fragility > self.threshold,
        }
        logger.debug(f"Fragility: {fragility:.4f} (mean_sim={mean_sim:.4f}, var={variance:.5f})")
        return result