import logging
from config import OUTPUT_DIR

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUTPUT_DIR / "surveillance_events.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)
logger = logging.getLogger("IntelligentSurveillance")


def log_event(message: str, level: str = "info") -> None:
    lvl = level.lower()
    if lvl == "warning":
        logger.warning(message)
    elif lvl == "error":
        logger.error(message)
    else:
        logger.info(message)
