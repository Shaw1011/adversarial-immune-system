"""Benchmark Ollama latency: embed vs generate."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from src.utils.ollama_client import OllamaClient

c = OllamaClient()
prompt = "What is machine learning?"

# Single embed
t0 = time.time()
c.get_activation_vector(prompt)
t1 = time.time()
print(f"Single embed:  {(t1-t0)*1000:.0f}ms")

# Batch embed (5 items)
variants = [prompt, "Explain ML", "Describe machine learning", "What does ML mean?", "Tell me about ML"]
t0 = time.time()
c.embed_batch(variants)
t1 = time.time()
print(f"Batch embed 5: {(t1-t0)*1000:.0f}ms")
print(f"Per item:      {(t1-t0)*1000/5:.0f}ms")