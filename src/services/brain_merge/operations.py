"""Per-engine merge receipts. One writer, including across API worker processes.

Use the same persistent volume as the backup worker. Atomic replacements keep
readers from seeing partially written reports. Never persist an access key.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from contextlib import contextmanager

from src.core.backups.jobs import backups_dir
from src.services.brain_merge.errors import BrainMergeError
from src.services.brain_merge.preview import digest, stale


def busy():
    return BrainMergeError("The merge is still running.", code="BRAIN_MERGE_IN_PROGRESS")


def missing():
    return BrainMergeError(
        "Merge operation not found.", code="BRAIN_MERGE_UNKNOWN", status_code=404
    )


class Receipt:
    def __init__(self, operation_id: str):
        self.path = backups_dir() / "merges" / (digest(operation_id) + ".json")

    @contextmanager
    def claim(self):
        import fcntl

        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise busy() from None
            yield

    def read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def write(self, entry):
        # Index completed receipts by output so clear/delete can erase passages
        # and names without scanning every other team's report.
        if entry["status"] == "completed":
            index = self.path.with_name(f"{digest(entry['output'])}-{self.path.stem}.owner")
            index.touch(mode=0o600)
        descriptor, name = tempfile.mkstemp(dir=self.path.parent, prefix=".merge-")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump(entry, file, ensure_ascii=False, allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def complete(self, service, entry):
        current = service.data.get_brain(entry["output"])
        if not current or current.id != entry["generation"]:
            raise stale()
        return {**entry["result"], "pat": current.pat}

    def recover(self, service, entry):
        """Only reclaim an interrupted output with proven registry ownership.

        Caller owns the receipt lock. Never infer completion from existence.
        """
        if entry["status"] != "running":
            return entry
        output = entry["output"]
        with service.lifecycle.lock_brains(output):
            current = service.data.get_brain(output)
            if current is not None:
                if current.id != entry.get("generation"):
                    raise BrainMergeError(
                        "The interrupted output needs reconciliation.",
                        code="BRAIN_MERGE_RECOVERY",
                        status_code=503,
                    )
                service.lifecycle.delete_unlocked(output)
            entry.update(status="failed", code="BRAIN_MERGE_INTERRUPTED")
            self.write(entry)
        return entry


def forget_reports(brain_id: str) -> None:
    """Called under the lifecycle lock, including for a clear without delete."""
    folder = backups_dir() / "merges"
    for index in folder.glob(f"{digest(brain_id)}-*.owner"):
        identifier = index.stem.split("-", 1)[1]
        if not re.fullmatch(r"[a-f0-9]{64}", identifier):
            continue
        path = folder / f"{identifier}.json"
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            entry = {}
        if entry.get("output") == brain_id and entry.get("status") == "completed":
            path.unlink(missing_ok=True)
        index.unlink(missing_ok=True)


def status(service, operation_id: str) -> dict:
    receipt = Receipt(operation_id)
    entry = receipt.read()
    # The writer takes the lock before validating sources, even when it has
    # not created its first receipt yet. A retry in that interval is running.
    if not entry or entry["status"] == "running":
        try:
            with receipt.claim():
                entry = receipt.read()
                if not entry:
                    raise missing()
                entry = receipt.recover(service, entry)
        except BrainMergeError as exc:
            if exc.code != "BRAIN_MERGE_IN_PROGRESS":
                raise
            return {"status": "running"}
    if entry["status"] == "completed":
        return {"status": "completed", "result": receipt.complete(service, entry)}
    return {"status": "failed", "code": entry["code"]}
