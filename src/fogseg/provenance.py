"""What a derived table was made from, recorded next to it, so a later step can refuse a stale table.

`fogseg validate` writes the case table from the label store, the split file and the observation tables.
`fogseg diagnose` reads that table back; if any of those inputs changed since, the table no longer
describes them, and the diagnosis would mix two versions.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import fogseg

CHUNK_BYTES = 1 << 20
OPENING_FIELDS = [
    "opened",
    "command",
    "season",
    "mode",
    "label_store_created",
    "split",
    "held_out_cases",
    "fogseg_version",
]


def record_path(table_path: Path) -> Path:
    """The file next to a table that records its inputs."""
    return table_path.with_suffix(".json")


def file_digest(path: Path) -> str | None:
    """SHA-256 of a file's content, or None if there is no such file."""
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def attrs_digest(attrs: dict) -> str:
    """SHA-256 of a store's attributes: its parameters, version and creation time."""
    return hashlib.sha256(json.dumps(attrs, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def input_record(label_store_attrs: dict, split_path: Path | None, observation_paths: list[Path]) -> dict:
    """The inputs of a case table: the label store's attributes and the content of the input files."""
    return {
        "label_store": attrs_digest(label_store_attrs),
        "split": None if split_path is None else file_digest(split_path),
        "observations": {path.name: file_digest(path) for path in observation_paths},
    }


def write_record(table_path: Path, inputs: dict, **details: object) -> None:
    """Record `inputs` (checked by `check_record`) and `details` (for people only) next to the table."""
    record = {
        "inputs": inputs,
        "details": details,
        "fogseg_version": fogseg.__version__,
        "written": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    record_path(table_path).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_opening(
    log_path: Path,
    command: str,
    season: str,
    mode: str,
    label_store_created: str,
    split: str | None,
    held_out_cases: int,
) -> int:
    """Add one line to the log of held-out openings; the number of openings it now lists.

    Every command that opens the held-out set writes the same `OPENING_FIELDS`, so the log stays one table.
    """
    row = {
        "opened": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "command": command,
        "season": season,
        "mode": mode,
        "label_store_created": label_store_created,
        "split": split,
        "held_out_cases": held_out_cases,
        "fogseg_version": fogseg.__version__,
    }
    is_new = not log_path.exists()
    if not is_new:
        with log_path.open(encoding="utf-8", newline="") as file:
            header = next(csv.reader(file), [])
        if header != OPENING_FIELDS:
            raise ValueError(
                f"{log_path} has the columns {header}, not {OPENING_FIELDS}; keep it and start a new one"
            )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OPENING_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    with log_path.open(encoding="utf-8", newline="") as file:
        return sum(1 for _ in csv.DictReader(file))


def check_record(table_path: Path, inputs: dict, rerun: str) -> None:
    """Refuse a table whose recorded inputs differ from `inputs`, or that has no record; `rerun` remakes it."""
    path = record_path(table_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, so {table_path} cannot be checked; run `{rerun}` again")
    recorded = json.loads(path.read_text(encoding="utf-8"))["inputs"]
    changed = sorted(key for key in inputs if recorded.get(key) != inputs[key])
    if changed:
        raise ValueError(
            f"{table_path} was made from other inputs than there are now ({', '.join(changed)} changed); "
            f"run `{rerun}` again"
        )
