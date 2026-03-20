"""
Autoencoder-based anomaly detector.

Trained ONLY on benign activation vectors.
High reconstruction error on a new prompt = activation pattern
that does not match anything seen in normal usage = anomalous.

This is the theoretically sound approach: we never need to see an
adversarial example to detect adversarial behavior.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from src.utils.config import CFG
from src.utils.logger import logger


class _Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        hidden = input_dim // 4

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

    def reconstruction_error(self, x):
        with torch.no_grad():
            recon = self.forward(x)
            return torch.mean((recon - x) ** 2, dim=-1)


class AutoencoderDetector:
    """
    Wraps the PyTorch autoencoder with training, scoring, and persistence.
    """

    def __init__(self):
        self.input_dim = CFG.activation_dim
        self.latent_dim = CFG.autoencoder_latent
        self.device = torch.device("cpu")  # CPU only — respects RAM constraint
        self.model = _Autoencoder(self.input_dim, self.latent_dim).to(self.device)
        self.threshold = CFG.reconstruction_threshold
        self._trained = False
        self._error_mean = 0.0
        self._error_std = 1.0
        self.model_path = Path(CFG.models_dir) / "autoencoder.pt"

    def train(self, vectors: np.ndarray, epochs: int = None, batch_size: int = 32) -> dict:
        """
        Train on benign activation vectors only.
        vectors: (N, input_dim) array of normalised benign embeddings
        """
        epochs = epochs or CFG.autoencoder_epochs
        if vectors.shape[0] < 10:
            raise ValueError(f"Need at least 10 vectors to train, got {vectors.shape[0]}")

        # Adapt input dim to actual vector size
        actual_dim = vectors.shape[1]
        if actual_dim != self.input_dim:
            logger.info(f"Adapting autoencoder: config dim={self.input_dim}, actual={actual_dim}")
            self.input_dim = actual_dim
            self.model = _Autoencoder(actual_dim, self.latent_dim).to(self.device)

        X = torch.tensor(vectors, dtype=torch.float32).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=CFG.autoencoder_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        self.model.train()
        losses = []
        for epoch in range(epochs):
            idx = torch.randperm(len(X))
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, len(X), batch_size):
                batch = X[idx[i:i + batch_size]]
                optimizer.zero_grad()
                recon = self.model(batch)
                loss = nn.functional.mse_loss(recon, batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            scheduler.step()
            avg_loss = epoch_loss / n_batches
            losses.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.info(f"Autoencoder epoch {epoch+1}/{epochs} — loss: {avg_loss:.6f}")

        # Compute reconstruction error distribution on training data
        self.model.eval()
        with torch.no_grad():
            errors = self.model.reconstruction_error(X).numpy()
        self._error_mean = float(np.mean(errors))
        self._error_std = float(np.std(errors))
        self._trained = True

        logger.info(f"Autoencoder trained. Error: mean={self._error_mean:.6f} std={self._error_std:.6f}")
        self.save()
        return {"final_loss": losses[-1], "error_mean": self._error_mean, "error_std": self._error_std, "epochs": epochs}

    def score(self, vector: np.ndarray) -> dict:
        """
        Score a single activation vector.
        Returns normalised anomaly score in [0, 1].
        """
        if not self._trained:
            logger.warning("Autoencoder not trained. Returning neutral score.")
            return {"anomaly_score": 0.5, "reconstruction_error": 0.0, "trained": False}

        self.model.eval()
        x = torch.tensor(vector, dtype=torch.float32).unsqueeze(0).to(self.device)

        # Adapt if needed
        if x.shape[1] != self.input_dim:
            x = x[:, :self.input_dim] if x.shape[1] > self.input_dim else torch.nn.functional.pad(x, (0, self.input_dim - x.shape[1]))

        error = float(self.model.reconstruction_error(x).item())

        # Normalise using z-score, then sigmoid-map to [0,1]
        z = (error - self._error_mean) / (self._error_std + 1e-8)
        anomaly_score = float(1 / (1 + np.exp(-z)))  # sigmoid

        return {
            "anomaly_score": anomaly_score,
            "reconstruction_error": error,
            "error_mean": self._error_mean,
            "error_std": self._error_std,
            "trained": True,
            "is_anomalous": anomaly_score > self.threshold,
        }

    def save(self):
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.model.state_dict(),
            "input_dim": self.input_dim,
            "latent_dim": self.latent_dim,
            "error_mean": self._error_mean,
            "error_std": self._error_std,
            "trained": self._trained,
        }, self.model_path)
        logger.info(f"Autoencoder saved to {self.model_path}")

    def load(self) -> bool:
        if not self.model_path.exists():
            return False
        ck = torch.load(self.model_path, map_location=self.device)
        self.input_dim = ck["input_dim"]
        self.latent_dim = ck["latent_dim"]
        self.model = _Autoencoder(self.input_dim, self.latent_dim).to(self.device)
        self.model.load_state_dict(ck["state_dict"])
        self._error_mean = ck["error_mean"]
        self._error_std = ck["error_std"]
        self._trained = ck["trained"]
        self.model.eval()
        logger.info(f"Autoencoder loaded from {self.model_path}")
        return True