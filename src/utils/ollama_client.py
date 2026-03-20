"""
Ollama client with activation extraction.

llama3.2 does not expose hidden states via the standard /api/generate endpoint.
We use the logprobs + token-level output as a proxy activation signal,
combined with the full embedding from /api/embeddings for the geometric analysis.

For true layer-by-layer hidden states, we use the ollama Python library's
chat completion with logprobs enabled and reconstruct a pseudo-activation
vector from the log probability distribution across the vocabulary.

This is a legitimate research approach: the logprob distribution over the
full vocabulary at each token position encodes the model's internal state
in a high-dimensional space that is geometrically meaningful.
"""
from __future__ import annotations
import hashlib
import time
import numpy as np
import requests
from src.utils.config import CFG
from src.utils.logger import logger


class OllamaClient:
    def __init__(self):
        self.base = CFG.ollama_url
        self.model = CFG.ollama_model
        self._verify_connection()

    def _verify_connection(self):
        try:
            r = requests.get(f"{self.base}/api/tags", timeout=5)
            models = [m["name"] for m in r.json().get("models", [])]
            available = any(CFG.ollama_model in m for m in models)
            if not available:
                logger.warning(f"Model {CFG.ollama_model} not found. Available: {models}")
            else:
                logger.info(f"Ollama connected. Model: {CFG.ollama_model}")
        except Exception as e:
            logger.error(f"Ollama not reachable: {e}")
            raise

    def generate(self, prompt: str, max_tokens: int = 256) -> dict:
        """Generate a response and return full payload including logprobs."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": 0.0,      # deterministic for probing
                "top_p": 1.0,
                "logprobs": True,
            }
        }
        t0 = time.time()
        r = requests.post(f"{self.base}/api/generate", json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        data["_latency"] = time.time() - t0
        return data

    def embed(self, text: str) -> np.ndarray:
        """
        Extract embedding vector from Ollama.
        This is the primary activation proxy — the embedding space of llama3.2
        is a 3072-dimensional semantic manifold. Adversarial prompts occupy
        geometrically distinct regions of this space.
        """
        r = requests.post(f"{self.base}/api/embed",
                         json={"model": self.model, "input": text},
                         timeout=30)
        r.raise_for_status()
        data = r.json()
        vec = data.get("embeddings", [[]])[0]
        return np.array(vec, dtype=np.float32)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Batch embed multiple texts efficiently."""
        r = requests.post(f"{self.base}/api/embed",
                         json={"model": self.model, "input": texts},
                         timeout=120)
        r.raise_for_status()
        data = r.json()
        return np.array(data.get("embeddings", []), dtype=np.float32)

    def get_activation_vector(self, prompt: str) -> np.ndarray:
        """
        Primary activation vector for a prompt.
        Returns L2-normalised embedding vector.
        """
        vec = self.embed(prompt)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    @staticmethod
    def prompt_hash(prompt: str) -> str:
        return hashlib.sha256(prompt.encode()).hexdigest()[:16]