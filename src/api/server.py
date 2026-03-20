"""
Adversarial Immune System — REST API Server

Endpoints:
  POST /audit          — audit a single prompt
  POST /feedback       — submit ground truth label (RL loop)
  GET  /stats          — system statistics
  GET  /health         — health check
"""
import io
import sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.immune_system import AdversarialImmuneSystem
from src.utils.logger import logger

app = Flask(__name__)
CORS(app)

# Single instance — loaded once at startup
_ais = None

def get_ais() -> AdversarialImmuneSystem:
    global _ais
    if _ais is None:
        _ais = AdversarialImmuneSystem()
    return _ais


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "llama3.2"})


@app.route("/audit", methods=["POST"])
def audit():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400
    if len(prompt) > 8000:
        return jsonify({"error": "prompt exceeds 8000 character limit"}), 400
    try:
        result = get_ais().audit(prompt, store_result=True)
        return jsonify(result.to_dict())
    except Exception as e:
        logger.error(f"Audit error: {e}")
        return jsonify({"error": "Audit failed. Is Ollama running?"}), 500


@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    label  = (data.get("label") or "").strip()
    if not prompt or label not in ("benign", "adversarial"):
        return jsonify({"error": "prompt and label (benign|adversarial) are required"}), 400
    try:
        get_ais().feedback(prompt, label)
        return jsonify({"message": "Feedback stored. System updated."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def stats():
    try:
        s = get_ais().memory.stats()
        return jsonify(s)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    logger.info("Starting Adversarial Immune System API on http://127.0.0.1:6000")
    app.run(host="127.0.0.1", port=6000, debug=False)