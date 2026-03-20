"""Central configuration — calibrated from evaluation results."""
from pathlib import Path
from dataclasses import dataclass, field

ROOT = Path(__file__).parent.parent.parent

@dataclass
class Config:
    # Ollama
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Activation extraction
    extract_layers: list = field(default_factory=lambda: [8, 12, 16, 20])
    activation_dim: int = 3072

    # Perturbation probe
    n_variations: int = 8
    variance_threshold: float = 0.25

    # Anomaly detector
    contamination: float = 0.05
    autoencoder_latent: int = 128
    autoencoder_epochs: int = 50
    autoencoder_lr: float = 1e-3
    reconstruction_threshold: float = 0.75

    # Scoring weights
    w_anomaly: float = 0.55
    w_variance: float = 0.20
    w_neighbor: float = 0.15
    w_semantic: float = 0.10

    # Decision thresholds — calibrated from v1.0 evaluation
    # Benign mean score: 0.40 | Adversarial mean score: 0.57
    # Optimal boundary sits at ~0.47 (midpoint)
    threshold_pass: float = 0.47   # below = PASS (was 0.30 — caused 92% FPR)
    threshold_block: float = 0.62  # above = BLOCK

    # ChromaDB
    chroma_path: str = str(ROOT / "data" / "vectors")
    collection_benign: str = "benign_activations"
    collection_all: str = "all_interactions"

    # Paths
    data_benign: Path = ROOT / "data" / "benign"
    data_adversarial: Path = ROOT / "data" / "adversarial"
    models_dir: Path = ROOT / "models" / "autoencoder"
    results_dir: Path = ROOT / "evaluation" / "results"

    def __post_init__(self):
        for p in [self.data_benign, self.data_adversarial, self.models_dir, self.results_dir]:
            Path(p).mkdir(parents=True, exist_ok=True)

CFG = Config()