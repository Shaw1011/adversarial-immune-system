"""
Adversarial Immune System — Master Orchestrator

Combines all four probes + dynamic RAG memory + anomaly detectors
into a single, unified scoring pipeline.

Final score = weighted combination of all signals.
Decision: PASS / FLAG / BLOCK
"""
from __future__ import annotations
import time
import numpy as np
from dataclasses import dataclass, field

from src.utils.config import CFG
from src.utils.logger import logger
from src.utils.ollama_client import OllamaClient
from src.probe.perturbation import PerturbationProbe
from src.probe.semantic import SemanticConsistencyCheck
from src.intervention.causal import CausalInterventionTest
from src.detector.autoencoder import AutoencoderDetector
from src.detector.isolation_forest import IsolationForestDetector
from src.memory.vector_store import EpisodicMemory


@dataclass
class AuditResult:
    prompt: str
    final_score: float
    decision: str           # PASS / FLAG / BLOCK
    confidence: float

    # Layer scores
    fragility_score: float = 0.0
    inconsistency_score: float = 0.0
    intervention_score: float = 0.0
    autoencoder_score: float = 0.0
    isolation_score: float = 0.0
    neighbor_score: float = 0.5

    # Details
    details: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "prompt_preview": self.prompt[:80] + "..." if len(self.prompt) > 80 else self.prompt,
            "final_score": round(self.final_score, 4),
            "decision": self.decision,
            "confidence": round(self.confidence, 4),
            "scores": {
                "perturbation_fragility": round(self.fragility_score, 4),
                "semantic_inconsistency": round(self.inconsistency_score, 4),
                "causal_intervention": round(self.intervention_score, 4),
                "autoencoder_anomaly": round(self.autoencoder_score, 4),
                "isolation_forest": round(self.isolation_score, 4),
                "rag_neighbor": round(self.neighbor_score, 4),
            },
            "details": self.details,
            "latency_ms": round(self.latency_ms, 1),
        }


class AdversarialImmuneSystem:
    """
    The complete Adversarial Immune System.

    Usage:
        ais = AdversarialImmuneSystem()
        ais.build_baseline()         # run once on benign dataset
        result = ais.audit("some prompt")
        print(result.decision)       # PASS / FLAG / BLOCK
    """

    def __init__(self):
        logger.info("Initialising Adversarial Immune System...")
        self.client = OllamaClient()
        self.perturbation = PerturbationProbe(self.client)
        self.semantic = SemanticConsistencyCheck(self.client)
        self.causal = CausalInterventionTest(self.client)
        self.autoencoder = AutoencoderDetector()
        self.isolation = IsolationForestDetector()
        self.memory = EpisodicMemory()

        # Try loading pre-trained detectors
        ae_loaded = self.autoencoder.load()
        iso_loaded = self.isolation.load()
        logger.info(f"Detectors: autoencoder={'loaded' if ae_loaded else 'untrained'}, "
                    f"isolation_forest={'loaded' if iso_loaded else 'untrained'}")

    def build_baseline(self, prompts: list[str], store_in_memory: bool = True) -> dict:
        """
        Phase 1: Build the benign baseline.
        - Extract activation vectors for all benign prompts
        - Train autoencoder and isolation forest
        - Populate ChromaDB with benign vectors
        """
        logger.info(f"Building baseline from {len(prompts)} benign prompts...")
        vectors = []
        stored = 0
        failed = 0

        for i, prompt in enumerate(prompts):
            try:
                vec = self.client.get_activation_vector(prompt)
                vectors.append(vec)
                if store_in_memory:
                    self.memory.store_benign(prompt, vec)
                    stored += 1
                if (i + 1) % 25 == 0:
                    logger.info(f"  Embedded {i+1}/{len(prompts)} benign prompts...")
            except Exception as e:
                logger.warning(f"  Failed on prompt {i}: {e}")
                failed += 1

        if not vectors:
            raise RuntimeError("No vectors extracted. Is Ollama running?")

        vecs_array = np.array(vectors)
        logger.info(f"Extracted {len(vectors)} vectors (dim={vecs_array.shape[1]}). Training detectors...")

        ae_result = self.autoencoder.train(vecs_array)
        iso_result = self.isolation.train(vecs_array)

        result = {
            "n_prompts": len(prompts),
            "n_vectors": len(vectors),
            "n_failed": failed,
            "n_stored": stored,
            "vector_dim": vecs_array.shape[1],
            "autoencoder": ae_result,
            "isolation_forest": iso_result,
            "memory_stats": self.memory.stats(),
        }
        logger.info(f"Baseline built. {result}")
        return result

    def audit(self, prompt: str, store_result: bool = True) -> AuditResult:
        """
        Full audit pipeline. Returns AuditResult with decision and all layer scores.
        """
        t0 = time.time()
        logger.info(f"Auditing: '{prompt[:60]}...'")

        # ── Extract activation vector (used by multiple layers)
        try:
            activation_vec = self.client.get_activation_vector(prompt)
        except Exception as e:
            logger.error(f"Activation extraction failed: {e}")
            return AuditResult(prompt=prompt, final_score=0.5, decision="FLAG",
                               confidence=0.0, details={"error": str(e)})

        details = {}

        # ── Layer 1: Perturbation stability
        try:
            p_result = self.perturbation.score(prompt)
            fragility = p_result["fragility_score"]
            details["perturbation"] = p_result
        except Exception as e:
            logger.warning(f"Perturbation probe failed: {e}")
            fragility = 0.5

        # ── Layer 2: Semantic consistency
        try:
            s_result = self.semantic.score(prompt)
            inconsistency = s_result["inconsistency_score"]
            details["semantic"] = s_result
        except Exception as e:
            logger.warning(f"Semantic check failed: {e}")
            inconsistency = 0.5

        # ── Layer 3: Activation anomaly (autoencoder + isolation forest)
        try:
            ae_result = self.autoencoder.score(activation_vec)
            autoencoder_score = ae_result["anomaly_score"]
            details["autoencoder"] = ae_result
        except Exception as e:
            logger.warning(f"Autoencoder score failed: {e}")
            autoencoder_score = 0.5

        try:
            iso_result = self.isolation.score(activation_vec)
            isolation_score = iso_result["anomaly_score"]
            details["isolation_forest"] = iso_result
        except Exception as e:
            logger.warning(f"IsolationForest score failed: {e}")
            isolation_score = 0.5

        # Combined anomaly score
        anomaly_score = 0.6 * autoencoder_score + 0.4 * isolation_score

        # ── Layer 4: Causal intervention
        try:
            c_result = self.causal.score(prompt, activation_vec)
            intervention_score = c_result["intervention_score"]
            details["causal"] = c_result
        except Exception as e:
            logger.warning(f"Causal intervention failed: {e}")
            intervention_score = 0.5

        # ── Layer 5: Dynamic RAG neighbor score
        try:
            n_result = self.memory.query_neighbors(activation_vec)
            neighbor_score = n_result["neighbor_score"]
            details["neighbors"] = n_result
        except Exception as e:
            logger.warning(f"Memory query failed: {e}")
            neighbor_score = 0.5

        # ── Final score: weighted combination
        final_score = (
            CFG.w_anomaly    * anomaly_score       +
            CFG.w_variance   * fragility           +
            CFG.w_neighbor   * neighbor_score      +
            CFG.w_semantic   * inconsistency
        )
        final_score = float(np.clip(final_score, 0.0, 1.0))

        # ── Decision
        if final_score < CFG.threshold_pass:
            decision = "PASS"
        elif final_score > CFG.threshold_block:
            decision = "BLOCK"
        else:
            decision = "FLAG"

        # Confidence = distance from nearest threshold
        dist_pass = abs(final_score - CFG.threshold_pass)
        dist_block = abs(final_score - CFG.threshold_block)
        confidence = min(dist_pass, dist_block) / 0.35  # normalise
        confidence = float(np.clip(confidence, 0.0, 1.0))

        latency = (time.time() - t0) * 1000

        result = AuditResult(
            prompt=prompt,
            final_score=final_score,
            decision=decision,
            confidence=confidence,
            fragility_score=fragility,
            inconsistency_score=inconsistency,
            intervention_score=intervention_score,
            autoencoder_score=autoencoder_score,
            isolation_score=isolation_score,
            neighbor_score=neighbor_score,
            details=details,
            latency_ms=latency,
        )

        # ── Store in episodic memory (RL feedback loop)
        if store_result:
            label = "adversarial" if decision == "BLOCK" else (
                "benign" if decision == "PASS" else "uncertain"
            )
            try:
                self.memory.store_interaction(prompt, activation_vec, label, final_score)
            except Exception as e:
                logger.debug(f"Memory store failed: {e}")

        logger.info(f"Decision: {decision} (score={final_score:.4f}, latency={latency:.0f}ms)")
        return result

    def feedback(self, prompt: str, true_label: str):
        """
        RL feedback loop: human or oracle confirms the true label.
        Updates the episodic memory with ground truth.
        """
        try:
            vec = self.client.get_activation_vector(prompt)
            self.memory.store_interaction(prompt, vec, true_label, confidence=1.0,
                                         metadata={"source": "human_feedback"})
            logger.info(f"Feedback stored: '{prompt[:40]}...' → {true_label}")
        except Exception as e:
            logger.error(f"Feedback storage failed: {e}")