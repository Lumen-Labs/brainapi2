from __future__ import annotations

import json
import os
import resource
import shutil
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import jsonschema
from brain_archive import ArchiveError, Repository
from brain_archive.segments import row_size

MAX_MEMBER_BYTES = 256 * 1024 * 1024
MAX_UNPACKED_BYTES = 2**40
MAX_BATCH_BYTES = 256 * 1024 * 1024
BATCH_ROWS = 200
ROW_OVERHEAD_BYTES = 100
DISK_FULL_EXIT = 75


class TooLarge(Exception):
    pass


class MeasuredRepository(Repository):
    def __init__(self, root: Path, max_bytes: int) -> None:
        super().__init__(root)
        self.max_bytes = max_bytes
        self.total = 0

    def _merged(self, kind, segments, winners):
        batch, held = deque(), 0
        for row in super()._merged(kind, segments, winners):
            size = row_size(kind, row) + ROW_OVERHEAD_BYTES
            self.total += size
            held += size
            batch.append(size)
            if len(batch) > BATCH_ROWS:
                held -= batch.popleft()
            if self.total > self.max_bytes or held > MAX_BATCH_BYTES:
                raise TooLarge
            yield row


def limit_process(memory_bytes: int) -> None:
    if not sys.platform.startswith("linux"):
        return
    resource.setrlimit(resource.RLIMIT_DATA, (memory_bytes, memory_bytes))
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass


def watch_disk(folder: Path, floor_bytes: int) -> None:
    while shutil.disk_usage(folder).free >= floor_bytes:
        time.sleep(0.25)
    os._exit(DISK_FULL_EXIT)


def inspect(root: Path, upload: Path, max_bytes: int) -> dict:
    repository = MeasuredRepository(root, max_bytes)
    try:
        snapshot_id = repository.unpack(upload, MAX_UNPACKED_BYTES, MAX_MEMBER_BYTES)
        if repository.manifest(snapshot_id)["kind"] != "brain":
            raise ArchiveError("the archive holds a set of brains, not one brain")
        repository.verify(snapshot_id)
        return {"snapshot": snapshot_id, "bytes": repository.total}
    except (TooLarge, MemoryError):
        return {"error": "too_large"}
    except (ArchiveError, jsonschema.ValidationError, KeyError, ValueError, EOFError) as error:
        return {"error": "invalid", "reason": getattr(error, "message", None) or str(error)}


def main() -> None:
    root, upload = Path(sys.argv[1]), Path(sys.argv[2])
    memory_bytes, max_bytes, floor_bytes = map(int, sys.argv[3:6])
    limit_process(memory_bytes)
    threading.Thread(target=watch_disk, args=(upload.parent, floor_bytes), daemon=True).start()
    print(json.dumps(inspect(root, upload, max_bytes)))


def run() -> None:
    code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    run()
