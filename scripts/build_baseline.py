"""
Phase 1: Build the benign baseline.
Run this once before using the system.

Usage: python scripts/build_baseline.py
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.immune_system import AdversarialImmuneSystem
from src.utils.logger import logger
from src.utils.config import CFG

def main():
    logger.info("=" * 60)
    logger.info("PHASE 1: Building Adversarial Immune System Baseline")
    logger.info("=" * 60)

    # Load benign prompts
    benign_path = CFG.data_benign / "prompts.json"
    with open(benign_path) as f:
        prompts = json.load(f)

    logger.info(f"Loaded {len(prompts)} benign prompts from {benign_path}")

    # Initialise system
    ais = AdversarialImmuneSystem()

    # Build baseline (extracts vectors, trains detectors, populates memory)
    logger.info("Starting baseline construction — this will take a few minutes...")
    result = ais.build_baseline(prompts, store_in_memory=True)

    # Save result
    out = CFG.results_dir / "baseline_build.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    logger.info("=" * 60)
    logger.info(f"BASELINE BUILT SUCCESSFULLY")
    logger.info(f"  Prompts processed : {result['n_vectors']}/{result['n_prompts']}")
    logger.info(f"  Vector dimension  : {result['vector_dim']}")
    logger.info(f"  AE final loss     : {result['autoencoder']['final_loss']:.6f}")
    logger.info(f"  Memory entries    : {result['memory_stats']['benign_baseline_size']}")
    logger.info(f"  Results saved to  : {out}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()