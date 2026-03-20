"""Start the REST API server."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.api.server import app
from src.utils.logger import logger

logger.info("Starting AIS API on http://127.0.0.1:6000")
app.run(host="127.0.0.1", port=6000, debug=False)