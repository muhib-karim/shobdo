"""Public facade for the Shobdo local HTTP / ASGI OpenAI-compatible server (`shobdo serve`)."""

from __future__ import annotations

from shobdo.asgi import create_asgi_app
from shobdo.server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_REQUEST_BYTES,
    ShobdoBackend,
    _make_handler,
    create_server,
)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "MAX_REQUEST_BYTES",
    "ShobdoBackend",
    "_make_handler",
    "create_asgi_app",
    "create_server",
]
