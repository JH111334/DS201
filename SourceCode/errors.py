"""Project-specific failures used by scaffold contracts."""


class ProjectError(RuntimeError):
    """Base error for a failed project contract or gate."""


class ProjectContractError(ProjectError, ValueError):
    """Raised when input, output, schema, or configuration is invalid."""


class EvidenceGateError(ProjectError):
    """Raised when data/model/service evidence is incomplete."""


class AdapterDisabledError(ProjectError):
    """Raised because scaffold adapters cannot perform network operations."""
