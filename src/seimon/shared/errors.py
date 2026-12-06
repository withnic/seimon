"""Domain exception hierarchy and CLI exit codes."""


class SeimonError(Exception):
    """Base exception for all domain and runtime errors in seimon."""

    exit_code: int = 1

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class ValidationError(SeimonError):
    """Validation or schema error (exit code 1)."""

    exit_code: int = 1


class SecurityBoundaryError(SeimonError):
    """Path boundary or security constraint violation (exit code 3)."""

    exit_code: int = 3


class AudioDeviceError(SeimonError):
    """Audio input/output device error (exit code 4)."""

    exit_code: int = 4


class TrainingRuntimeError(SeimonError):
    """ML training or evaluation runtime error (exit code 5)."""

    exit_code: int = 5
