"""Central logging configuration for SmartOps Agent.

Uses the standard library ``logging`` module with a JSON‑compatible formatter.
Logs are written to ``logs/app.log`` and also emitted to the console.
Sensitive fields such as ``answer`` are deliberately omitted from the console output
to avoid accidental leakage.
"""

import json
import logging
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "app.log"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Build a dict with standard attributes plus any ``extra`` fields.
        log_record = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
        }
        # ``extra`` fields are stored in the record's __dict__ but not in reserved keys.
        extra_items = {
            k: v
            for k, v in record.__dict__.items()
            if k not in logging.LogRecord.__dict__
        }
        if extra_items:
            log_record.update(extra_items)
        return json.dumps(log_record)


logger = logging.getLogger("smartops")
logger.setLevel(logging.INFO)

# File handler – JSON lines
file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setFormatter(JsonFormatter())
logger.addHandler(file_handler)

# Console handler – simple text for developers
console_handler = logging.StreamHandler()
console_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
)
logger.addHandler(console_handler)

# Expose a module‑level logger instance for imports.
LOGGER = logger
