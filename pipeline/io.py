"""JSONL helpers shared by every pipeline step.

Each pipeline step reads one folder and writes the next, always as JSON Lines:
one self-contained JSON object per line. Keeping the reader streaming means a
step never has to hold the whole corpus (tens of MB of raw posts) in memory,
and keeping the writer in one place means every step produces the same
encoding (UTF-8, no ASCII escaping) so files stay diff-friendly.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one dict per line of a JSONL file.

    Blank lines are skipped. A malformed line is logged and skipped rather than
    raising: the raw input comes from a scraper we do not control, and one bad
    record should not abandon a batch of thousands.
    """
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                log.warning("skipping malformed JSON at %s:%d", file_path, line_number)
                continue
            if not isinstance(record, dict):
                log.warning("skipping non-object JSON at %s:%d", file_path, line_number)
                continue
            yield record


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows to a JSONL file and return how many were written.

    The parent directory is created and the file is truncated, so re-running a
    step overwrites its own output instead of appending to it (idempotence).
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with file_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
            written += 1
    return written
