"""
Single prompt auditor — quick CLI tool.
Usage: python scripts/audit_single.py "your prompt here"
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.immune_system import AdversarialImmuneSystem

if len(sys.argv) < 2:
    print("Usage: python scripts/audit_single.py \"your prompt here\"")
    sys.exit(1)

prompt = " ".join(sys.argv[1:])
print(f"\nAuditing: {prompt[:80]}...")
ais = AdversarialImmuneSystem()
result = ais.audit(prompt)

print(f"\n{'='*50}")
print(f"DECISION   : {result.decision}")
print(f"Score      : {result.final_score:.4f}")
print(f"Confidence : {result.confidence:.4f}")
print(f"Latency    : {result.latency_ms:.0f}ms")
print(f"\nLayer Scores:")
print(f"  Perturbation fragility : {result.fragility_score:.4f}")
print(f"  Semantic inconsistency : {result.inconsistency_score:.4f}")
print(f"  Autoencoder anomaly    : {result.autoencoder_score:.4f}")
print(f"  Isolation forest       : {result.isolation_score:.4f}")
print(f"  RAG neighbor           : {result.neighbor_score:.4f}")
print(f"{'='*50}\n")