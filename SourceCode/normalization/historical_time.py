"""Explicit BCE/CE year representation without ambiguous zero."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

try:
    from errors import ProjectContractError
except (ImportError, ValueError):
    from SourceCode.errors import ProjectContractError


class Era(str, Enum):  # noqa: UP042 -- preserve legacy str(Enum) behavior.
    """Supported historical eras."""

    BCE = "BCE"
    CE = "CE"


@dataclass(frozen=True, slots=True)
class HistoricalYear:
    """Represent a historical year with no civil year zero."""

    era: Era
    year: int

    def __post_init__(self) -> None:
        if self.year < 1:
            raise ProjectContractError("HistoricalYear.year must be positive")

    @property
    def astronomical(self) -> int:
        """Map 1 BCE to 0 and 1 CE to 1 for arithmetic only."""
        return self.year if self.era is Era.CE else 1 - self.year
