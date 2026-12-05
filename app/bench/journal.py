"""Durable incremental article results with CSV and Markdown exports.

Usage from the app directory::

    journal = Journal(Path("../out/bench/run"))
    journal.load_existing()
    journal.append(row)
    paths = journal.finalize()
"""

from __future__ import annotations

import csv
import errno
import json
import os
import tempfile
import threading
from dataclasses import fields
from pathlib import Path
from typing import TextIO

from bench.report import Row, write_dialogues, write_summary, write_transcript


class JournalError(RuntimeError):
    """The journal cannot safely read or write its result files."""


class JournalCorruptionError(JournalError):
    """A JSONL record is invalid and must be repaired explicitly."""


_CSV_FIELDS = tuple(field.name for field in fields(Row))


class Journal:
    """Append durable rows and produce stable article exports."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.results_path = self.out_dir / "results.jsonl"
        self.csv_path = self.out_dir / "results.csv"
        self.summary_path = self.out_dir / "summary.md"
        self.transcript_path = self.out_dir / "transcript.md"
        self._rows: list[Row] = []
        self._loaded = False
        self._needs_separator = False
        self._lock = threading.RLock()

    @property
    def rows(self) -> list[Row]:
        """Return a copy of the validated rows in append order."""
        with self._lock:
            if not self._loaded:
                self.load_existing()
            return list(self._rows)

    def load_existing(self) -> list[Row]:
        """Load valid JSONL rows without changing the source file."""
        with self._lock:
            if not self.results_path.exists():
                self._rows = []
                self._needs_separator = False
                self._loaded = True
                return []

            try:
                content = self.results_path.read_bytes()
            except OSError as exc:
                raise JournalError(f"Cannot read journal {self.results_path}: {exc}") from exc

            rows: list[Row] = []
            offset = 0
            line_number = 0
            needs_separator = False
            while offset < len(content):
                line_number += 1
                newline = content.find(b"\n", offset)
                if newline < 0:
                    raw = content[offset:]
                    offset = len(content)
                    needs_separator = True
                else:
                    raw = content[offset:newline]
                    offset = newline + 1

                if raw.endswith(b"\r"):
                    raw = raw[:-1]
                if not raw.strip():
                    raise JournalCorruptionError(
                        f"Blank JSONL record at {self.results_path}:{line_number}"
                    )
                try:
                    decoded = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    state = "unterminated final record" if needs_separator else "invalid record"
                    raise JournalCorruptionError(
                        f"{state} at {self.results_path}:{line_number}; "
                        "the original journal is unchanged"
                    ) from exc
                if not isinstance(decoded, dict):
                    raise JournalCorruptionError(
                        f"JSONL record at {self.results_path}:{line_number} is not an object; "
                        "the original journal is unchanged"
                    )
                try:
                    rows.append(Row(**decoded))
                except TypeError as exc:
                    raise JournalCorruptionError(
                        f"JSONL record at {self.results_path}:{line_number} does not match Row; "
                        "the original journal is unchanged"
                    ) from exc

            self._rows = rows
            self._needs_separator = needs_separator
            self._loaded = True
            return list(rows)

    def append(self, row: Row) -> None:
        """Append one complete JSONL record and sync it to stable storage."""
        if not isinstance(row, Row):
            raise TypeError("Journal.append expects a report.Row")
        with self._lock:
            if not self._loaded:
                self.load_existing()
            self.out_dir.mkdir(parents=True, exist_ok=True)
            payload = (
                json.dumps(
                    row.as_dict(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
                + b"\n"
            )
            created = not self.results_path.exists()
            try:
                with self.results_path.open("ab") as handle:
                    if self._needs_separator:
                        handle.write(b"\n")
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                raise JournalError(f"Cannot append to journal {self.results_path}: {exc}") from exc
            if created:
                _sync_directory(self.out_dir)
            self._rows.append(row)
            self._needs_separator = False

    def finalize(self) -> dict[str, Path]:
        """Atomically refresh the CSV, summary and transcript exports."""
        with self._lock:
            rows = self.rows
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._atomic_replace(self.csv_path, lambda temporary: self._write_csv(temporary, rows))
            self._atomic_replace(
                self.summary_path,
                lambda temporary: write_summary(temporary, rows),
            )
            self._atomic_replace(
                self.transcript_path,
                lambda temporary: write_transcript(temporary, rows),
            )
            dialogue = write_dialogues(self.out_dir, rows)
            return {
                "jsonl": self.results_path,
                "csv": self.csv_path,
                "summary": self.summary_path,
                "transcript": self.transcript_path,
                "dialogue": dialogue,
            }

    def _write_csv(self, path: Path, rows: list[Row]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=_CSV_FIELDS,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                record = row.as_dict()
                writer.writerow({name: _csv_value(record.get(name)) for name in _CSV_FIELDS})
            _flush_and_sync(handle)

    def _atomic_replace(self, destination: Path, write_temporary) -> None:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=self.out_dir,
        )
        os.close(descriptor)
        temporary = Path(name)
        try:
            write_temporary(temporary)
            with temporary.open("r+b") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            _sync_directory(self.out_dir)
        except Exception:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def _csv_value(value: object) -> object:
    """Keep scalars readable and encode compound values as compact JSON."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
    return value


def _flush_and_sync(handle: TextIO) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def _sync_directory(directory: Path) -> None:
    """Sync directory metadata where the platform supports directory handles."""
    if os.name == "nt":
        return
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        try:
            os.fsync(descriptor)
        except OSError as exc:
            # Some filesystems reject directory fsync. The file data is already synced.
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", 95)):
                raise
    finally:
        os.close(descriptor)
