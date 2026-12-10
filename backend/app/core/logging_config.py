
import json
import logging
from datetime import datetime, timezone
from app.core.request_context import correlation_id_var


class JsonFormatter(logging.Formatter):
    """Formats application logs as structured JSON."""



    FIELDS = (
        "event",
        "request_id",
        "provider",
        "model",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "status",
        "error_type",
    )

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        correlation_id = correlation_id_var.get()
        
        if correlation_id is not None:
            log_data["correlation_id"] = correlation_id

        for field in self.FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                log_data[field] = value


        return json.dumps(log_data, ensure_ascii=False, default=str)


def configure_logging() -> None:
    """Configure the application root logger with JSON output."""

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        root_logger.addHandler(handler)

    for handler in root_logger.handlers:
        handler.setFormatter(JsonFormatter())
        handler.setLevel(logging.INFO)
