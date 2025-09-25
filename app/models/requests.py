"""Pydantic request models for the API."""

from __future__ import annotations

from pydantic import BaseModel


class EmptyRequest(BaseModel):
    """Placeholder for endpoints that accept no body (keeps signatures explicit)."""

    pass
