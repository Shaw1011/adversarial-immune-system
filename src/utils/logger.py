"""Structured logger for the entire research project."""
import sys
from loguru import logger
from pathlib import Path

LOG_DIR = Path(__file__).parent.parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> — {message}")
logger.add(LOG_DIR / "ais_{time:YYYY-MM-DD}.log", level="DEBUG", rotation="1 day", retention="7 days")

__all__ = ["logger"]