# logger_setup.py
from loguru import logger
import os
import sys
from datetime import datetime

# Ensure log directory exists
LOG_DIR = os.getenv("LOG_DIR", "./logs")
os.makedirs(LOG_DIR, exist_ok=True)

# Log file path (timestamped)
LOG_FILE = os.path.join(LOG_DIR, f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

# Remove default handlers and re-add with custom formatting
logger.remove()

# Console handler (pretty)
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
           "<level>{level: <8}</level> | "
           "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
           "<level>{message}</level>",
    level= os.getenv("LOG_LEVEL", "ERROR"),#"ERROR",
)

# File handler (persistent logs)
logger.add(
    LOG_FILE,
    rotation="10 MB",
    retention="7 days",
    compression="zip",
    enqueue=True,
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
)

logger.info(f" Loguru initialized. Logs will be saved to {LOG_FILE}")
