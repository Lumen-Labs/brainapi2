from __future__ import annotations


class BrainMergeError(Exception):
    def __init__(self, message: str, *, code: str, status_code: int = 409):
        self.code = code
        self.status_code = status_code
        super().__init__(message)
