"""Retrieval interface independent of a concrete backend."""

from __future__ import annotations

from typing import Protocol

try:
    from contracts import TemporalHit, TemporalQuery
except (ImportError, ValueError):
    from SourceCode.contracts import TemporalHit, TemporalQuery


class Retriever(Protocol):
    """Return ranked, provenance-bearing results."""

    @property
    def version(self) -> str:
        """Return an immutable retriever version."""

    def search(self, request: TemporalQuery) -> tuple[TemporalHit, ...]:
        """Search an already approved local corpus."""
