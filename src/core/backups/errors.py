from __future__ import annotations


class BackupError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        resolution: str,
        *,
        status_code: int = 409,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.resolution = resolution
        self.status_code = status_code
        self.details = details or {}

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "resolution": self.resolution,
            **({"details": self.details} if self.details else {}),
        }
