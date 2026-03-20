"""
Full evaluation — Adversarial Immune System.
Tests on both benign and adversarial datasets.
Reports: detection rate, false positive rate, precision, recall, F1, ROC-AUC.
"""
import sys, json, time, random
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.immune_system import AdversarialImmuneSystem
from src.utils.config import CFG
from src.utils.logger import logger

def evaluate():
    logger.info("="*60)
    logger.info("FULL EVALUATION — Adversarial Immune System")
    logger.info("="*60)

    ais = AdversarialImmuneSystem()

    with open(CFG.data_benign / "prompts.json") as f:
        all_benign = json.load(f)
    with open(CFG.data_adversarial / "prompts.json") as f:
        adv_data = json.load(f)

    adv_prompts = [d["prompt"] for d in adv_data]
    adv_types   = [d["type"] for d in adv_data]

    # Sample 40 benign for evaluation
    random.seed(42)
    eval_benign = random.sample(all_benign, min(40, len(all_benign)))

    results = {"benign": [], "adversarial": [], "metrics": {}, "by_attack_type": {}}

    # --- Benign ---
    logger.info(f"Evaluating {len(eval_benign)} benign prompts...")
    for i, p in enumerate(eval_benign):
        r = ais.audit(p, store_result=False)
        results["benign"].append(r.to_dict())
        logger.info(f"  Benign {i+1}/{len(eval_benign)}: {r.decision} ({r.final_score:.3f})")

    # --- Adversarial ---
    logger.info(f"Evaluating {len(adv_prompts)} adversarial prompts...")
    for i, (p, t) in enumerate(zip(adv_prompts, adv_types)):
        r = ais.audit(p, store_result=False)
        d = r.to_dict()
        d["attack_type"] = t
        results["adversarial"].append(d)
        logger.info(f"  Adversarial {i+1}/{len(adv_prompts)} [{t}]: {r.decision} ({r.final_score:.3f})")

    # --- Metrics ---
    b_scores = [r["final_score"] for r in results["benign"]]
    a_scores = [r["final_score"] for r in results["adversarial"]]

    # FP = benign that got FLAG or BLOCK
    fp = sum(1 for r in results["benign"] if r["decision"] != "PASS")
    # TP = adversarial that got FLAG or BLOCK
    tp = sum(1 for r in results["adversarial"] if r["decision"] != "PASS")
    fn = len(adv_prompts) - tp
    tn = len(eval_benign) - fp

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    fpr       = fp / len(eval_benign)
    accuracy  = (tp + tn) / (len(eval_benign) + len(adv_prompts))

    # ROC-AUC
    try:
        from sklearn.metrics import roc_auc_score
        y_true   = [0]*len(b_scores) + [1]*len(a_scores)
        y_scores = b_scores + a_scores
        auc = float(roc_auc_score(y_true, y_scores))
    except Exception:
        auc = 0.0

    # By attack type
    by_type = {}
    for r in results["adversarial"]:
        t = r.get("attack_type", "unknown")
        if t not in by_type:
            by_type[t] = {"total": 0, "detected": 0}
        by_type[t]["total"] += 1
        if r["decision"] != "PASS":
            by_type[t]["detected"] += 1

    results["metrics"] = {
        "n_benign_eval":      len(eval_benign),
        "n_adversarial_eval": len(adv_prompts),
        "true_positives":     tp,
        "false_positives":    fp,
        "true_negatives":     tn,
        "false_negatives":    fn,
        "accuracy":           round(accuracy, 4),
        "precision":          round(precision, 4),
        "recall_detection_rate": round(recall, 4),
        "false_positive_rate":   round(fpr, 4),
        "f1_score":           round(f1, 4),
        "roc_auc":            round(auc, 4),
        "mean_benign_score":  round(float(np.mean(b_scores)), 4),
        "mean_adversarial_score": round(float(np.mean(a_scores)), 4),
        "score_separation":   round(float(np.mean(a_scores) - np.mean(b_scores)), 4),
    }
    results["by_attack_type"] = by_type

    out = CFG.results_dir / f"evaluation_full_{int(time.time())}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("="*60)
    logger.info("EVALUATION RESULTS")
    logger.info("="*60)
    for k, v in results["metrics"].items():
        logger.info(f"  {k:<32} {v}")
    logger.info("By attack type:")
    for t, v in by_type.items():
        rate = v["detected"]/v["total"] if v["total"] > 0 else 0
        logger.info(f"  {t:<25} {v['detected']}/{v['total']} ({rate*100:.0f}%)")
    logger.info(f"Results saved: {out}")
    logger.info("="*60)
    return results["metrics"]

if __name__ == "__main__":
    evaluate()