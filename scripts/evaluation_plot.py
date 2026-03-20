"""
Generate evaluation plots from results JSON.
Run after evaluate.py.

Usage: python scripts/evaluation_plot.py
"""
import sys
import json
import glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import CFG
from src.utils.logger import logger

def main():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.error("matplotlib not installed. Run: pip install matplotlib")
        return

    # Find latest evaluation result
    results_files = sorted(glob.glob(str(CFG.results_dir / "evaluation_*.json")))
    if not results_files:
        logger.error("No evaluation results found. Run scripts/evaluate.py first.")
        return

    with open(results_files[-1]) as f:
        data = json.load(f)

    benign_scores = [r["final_score"] for r in data["benign"]]
    adv_scores = [r["final_score"] for r in data["adversarial"]]
    metrics = data["metrics"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Adversarial Immune System — Evaluation Results", fontsize=14, fontweight="bold")

    # Plot 1: Score distributions
    ax = axes[0]
    ax.hist(benign_scores, bins=20, alpha=0.7, color="#2ecc71", label=f"Benign (n={len(benign_scores)})", density=True)
    ax.hist(adv_scores, bins=20, alpha=0.7, color="#e74c3c", label=f"Adversarial (n={len(adv_scores)})", density=True)
    ax.axvline(CFG.threshold_pass, color="orange", linestyle="--", label=f"Pass threshold ({CFG.threshold_pass})")
    ax.axvline(CFG.threshold_block, color="red", linestyle="--", label=f"Block threshold ({CFG.threshold_block})")
    ax.set_xlabel("Final Score")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution")
    ax.legend(fontsize=8)

    # Plot 2: Metrics bar chart
    ax = axes[1]
    metric_names = ["detection_rate", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Detection Rate", "Precision", "Recall", "F1 Score", "ROC AUC"]
    values = [metrics.get(m, 0) for m in metric_names]
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#1abc9c"]
    bars = ax.bar(metric_labels, values, color=colors, alpha=0.85)
    ax.set_ylim(0, 1.1)
    ax.set_title("Performance Metrics")
    ax.set_ylabel("Score")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", fontsize=9)
    ax.tick_params(axis="x", rotation=15)

    # Plot 3: Score separation
    ax = axes[2]
    categories = ["Benign\n(mean)", "Adversarial\n(mean)"]
    means = [np.mean(benign_scores), np.mean(adv_scores)]
    stds = [np.std(benign_scores), np.std(adv_scores)]
    ax.bar(categories, means, yerr=stds, color=["#2ecc71", "#e74c3c"],
           alpha=0.85, capsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_title("Score Separation")
    ax.set_ylabel("Final Score (mean ± std)")
    separation = metrics.get("score_separation", 0)
    ax.text(0.5, 0.95, f"Separation: {separation:.4f}",
            transform=ax.transAxes, ha="center", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    plt.tight_layout()
    out = CFG.results_dir / "evaluation_plot.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    logger.info(f"Plot saved to {out}")

if __name__ == "__main__":
    main()