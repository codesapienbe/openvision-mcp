import json
import logging
import re
from datetime import datetime
from typing import Optional, Any


class JSONFormatter(logging.Formatter):
    """Formatter that emits structured JSON with contextual fields and
    basic sanitization for sensitive values.

    Emits: timestamp, level, component, message, logger_name, correlation_id,
    request_id, user_id (when present on the LogRecord).
    """

    SENSITIVE_FIELD_SUBSTR = (
        "password",
        "token",
        "secret",
        "authorization",
        "api_key",
        "apikey",
    )

    def _mask_sensitive(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            # redact common bearer tokens
            value = re.sub(r"(Bearer\s+)[A-Za-z0-9\-\._~\+/=]+", r"\1[REDACTED]", value)
            # redact long token-looking strings
            value = re.sub(r"[A-Za-z0-9\-_]{20,}", "[REDACTED]", value)
            return value
        # non-string sensitive values are replaced with placeholder
        return "[REDACTED]"

    def _is_field_sensitive(self, key: str) -> bool:
        key_l = key.lower()
        return any(substr in key_l for substr in self.SENSITIVE_FIELD_SUBSTR)

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        # basic message sanitization: redact bearer tokens inline
        try:
            message = re.sub(r"(Bearer\s+)[A-Za-z0-9\-\._~\+/=]+", r"\1[REDACTED]", message)
        except Exception:
            # if regex fails for any reason, fall back to raw message
            pass

        payload = {
            "timestamp": datetime.utcfromtimestamp(record.created).isoformat() + "Z",
            "level": record.levelname,
            "component": getattr(record, "component", record.name),
            "message": message,
            "logger_name": record.name,
        }

        # include HTTP request context when available
        method = getattr(record, "method", None)
        path = getattr(record, "path", None)
        status = getattr(record, "status_code", None)
        if method:
            payload["method"] = method
        if path:
            payload["path"] = path
        if status is not None:
            payload["status_code"] = status

        # include common contextual fields if present on the record
        for ctx_key in ("correlation_id", "request_id", "user_id", "trace_id"):
            val = getattr(record, ctx_key, None)
            if val is not None:
                # mask if key name appears sensitive
                if self._is_field_sensitive(ctx_key):
                    payload[ctx_key] = self._mask_sensitive(val)
                else:
                    payload[ctx_key] = self._mask_sensitive(val)

        # include extra fields that are safe and non-standard
        # avoid leaking internals from LogRecord
        record_dict = record.__dict__
        extra = {}
        standard_keys = {
            "name",
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "message",
        }
        for k, v in record_dict.items():
            if k in standard_keys:
                continue
            if k in ("correlation_id", "request_id", "user_id", "trace_id", "component"):
                # already handled or intentionally excluded
                continue
            # skip internal/None values
            if v is None:
                continue
            # mask sensitive keys
            if self._is_field_sensitive(k):
                extra[k] = self._mask_sensitive(v)
            else:
                # only include basic serializable types to avoid surprises
                try:
                    json.dumps(v)
                    extra[k] = v
                except Exception:
                    extra[k] = str(v)

        if extra:
            payload["extra"] = extra

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload)


def get_logger(
    name: str = "app", log_file: Optional[str] = "application.log"
) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = JSONFormatter()

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    # avoid duplicate logs in root logger
    logger.propagate = False
    return logger
