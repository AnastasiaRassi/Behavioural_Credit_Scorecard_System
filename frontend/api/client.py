"""Transport: one place that sends a request and turns failures into `ServiceUnavailable`."""
import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

import streamlit as st

from .exceptions import ServiceUnavailable

# The package's logger, so every module's warnings share the one file handler.
logger = logging.getLogger(__package__)


def _log_to_file() -> None:
    """Mirror warnings into the shared log dir, so the dashboard's side of a failure
    sits next to the API's instead of only in the container's stdout."""
    if any(getattr(h, "_frontend_file", False) for h in logger.handlers):
        return
    folder = "testing" if os.environ.get("APP_ENV") == "test" else "app"
    path = Path(__file__).resolve().parents[2] / "backend" / "logs" / folder
    try:
        path.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path / "frontend.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    except OSError:
        return  # a read-only mount must not take the dashboard down
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler._frontend_file = True
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


_log_to_file()

# Overridable so the dashboard can be pointed at an API on another port without
# editing it, which is also what lets two instances run side by side.
BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8014")
TIMEOUT_SECONDS = 30
# OpenAI is cut off at 4 s by the API and the one-month search behind a turn takes
# about a second, so 20 s leaves room for both.
CHAT_TIMEOUT_SECONDS = 20

START_COMMAND = "docker compose up --build"


def request(
    path: str,
    payload: dict | None = None,
    method: str | None = None,
    token: str | None = None,
    timeout: float = TIMEOUT_SECONDS,
):
    url = BASE_URL + path
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    outgoing = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(outgoing, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exception:
        detail = exception.read().decode()[:400]
        code, request_id = _error_reference(detail, exception.headers)
        technical = f"{exception.code} {code or ''} ref={request_id or '-'} from {method or 'GET'} {url}: {detail}"
        logger.warning("%s", technical)
        raise ServiceUnavailable(
            technical, status=exception.code, code=code, request_id=request_id
        ) from exception
    except TimeoutError as exception:
        # A read that outlives the timeout raises this bare, not wrapped in URLError.
        # The chat turn is the call most likely to, so it must not take the page down.
        technical = f"no reply from {method or 'GET'} {url} within {timeout}s"
        logger.warning("%s", technical)
        raise ServiceUnavailable(technical, code="API_TIMEOUT") from exception
    except urllib.error.URLError as exception:
        technical = (
            f"cannot reach the API at {BASE_URL} ({exception}). "
            f"Start it with: {START_COMMAND}"
        )
        logger.warning("%s", technical)
        raise ServiceUnavailable(technical, code="API_UNREACHABLE") from exception


def _error_reference(body: str, headers) -> tuple[str | None, str | None]:
    """The API's error code and request id: from its JSON body, else its header."""
    try:
        parsed = json.loads(body)
    except ValueError:
        parsed = {}
    parsed = parsed if isinstance(parsed, dict) else {}
    return parsed.get("code"), parsed.get("request_id") or headers.get("X-Request-ID")


def _query(params: dict) -> str:
    supplied = {k: v for k, v in params.items() if v is not None}
    return f"?{urllib.parse.urlencode(supplied)}" if supplied else ""


def get(path: str, **params):
    return request(path + _query(params))


def post(path: str, payload: dict | None = None, **params):
    return request(path + _query(params), payload=payload or {})


def guard(exception: ServiceUnavailable) -> None:
    """Show a failure the user can act on, then stop the script."""
    st.error(str(exception))
    st.stop()
