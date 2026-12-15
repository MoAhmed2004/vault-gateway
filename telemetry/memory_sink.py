"""In-memory telemetry sink for the E4 measurement window, flushed to SQLite afterwards (IP-8, audit M-2).

IP-8 keeps disk I/O out of a latency measurement: while E4 requests are timed, the server-side log lives in RAM and
nothing is written to disk. `BufferedMemoryTelemetrySink` is the `TelemetrySink` the E4 gateway uses for that window.

- During the window `record_request`, `record_shadow`, `record_rate_limit` and `record_output_sanitizer` only append to
  a Python list under a lock. There is no SQLite connection, no writer thread and no file: `disk_writes` stays 0 and the
  database path does not exist yet. Rows that need field validation (the two Step 5C mappings) are validated at record
  time with the same functions the SQLite sink uses, so an invalid row fails where it is produced, never at the flush.
- After the window, `flush_to_sqlite(path)` opens a `SQLiteTelemetrySink` in unbounded mode, replays every buffered
  record in the order it was produced, waits for the commit and closes it. Only then does the database exist, and it
  holds exactly the rows the SQLite sink would have written, with the same schema checks. The flush is the single place
  this module touches disk, and it can run once.
- Accounting (Rule 1): `produced_count` counts every record handed in. Before the flush none is written; after it
  `produced == written + dropped + failed + lost` holds with the SQLite sink's counters (`written`, `dropped`,
  `failed`, `lost`), and the harness asserts `dropped == failed == lost == 0`. A record offered after the flush or
  after `close()` is counted as dropped, never silently discarded.

Imports only stdlib, `contracts` and the sibling writer.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from contracts.records import RequestLogRecord, ShadowRecord
from telemetry.writer import SQLiteTelemetrySink, output_sanitizer_row, rate_limit_row


class BufferedMemoryTelemetrySink:
    """A `TelemetrySink` that keeps every record in memory and writes SQLite only when `flush_to_sqlite` is called."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[tuple[str, Any]] = []
        self._produced = 0
        self._dropped = 0
        self._closed = False
        self._flushed = False
        self._disk_writes = 0
        self._flush_counts: dict[str, int] = {"produced": 0, "written": 0, "dropped": 0, "failed": 0, "lost": 0}

    # Producer API (RAM only)

    def _append(self, item: tuple[str, Any]) -> None:
        with self._lock:
            self._produced += 1
            if self._closed or self._flushed:
                self._dropped += 1
                return
            self._items.append(item)

    def record_request(self, record: RequestLogRecord) -> None:
        if not isinstance(record, RequestLogRecord):
            raise TypeError("record_request requires a RequestLogRecord")
        self._append(("request", record))

    def record_shadow(self, record: ShadowRecord) -> None:
        if not isinstance(record, ShadowRecord):
            raise TypeError("record_shadow requires a ShadowRecord")
        self._append(("shadow", record))

    def record_rate_limit(self, record: Mapping[str, Any]) -> None:
        rate_limit_row(record)  # validated now, as the SQLite sink does on the producer thread
        self._append(("rate_limit", dict(record)))

    def record_output_sanitizer(self, record: Mapping[str, Any]) -> None:
        output_sanitizer_row(record)
        self._append(("output_sanitizer", dict(record)))

    # State

    @property
    def healthy(self) -> bool:
        with self._lock:
            return not self._closed

    @property
    def produced_count(self) -> int:
        with self._lock:
            return self._produced

    @property
    def buffered_count(self) -> int:
        """Records held in memory and not yet flushed."""
        with self._lock:
            return len(self._items)

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def disk_writes(self) -> int:
        """Number of times this sink touched disk: 0 until `flush_to_sqlite` runs, then 1."""
        with self._lock:
            return self._disk_writes

    @property
    def flushed(self) -> bool:
        with self._lock:
            return self._flushed

    @property
    def flush_counts(self) -> dict[str, int]:
        """The SQLite sink's counters after the flush (zeros before it)."""
        with self._lock:
            return dict(self._flush_counts)

    # Lifecycle

    def flush(self, timeout: float = 5.0) -> None:
        """No-op: the buffer is in memory by design. `flush_to_sqlite` is the post-measurement write."""
        return None

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._closed = True

    def flush_to_sqlite(self, db_path: str | Path, *, timeout: float = 30.0) -> dict[str, int]:
        """Write every buffered record to a new SQLite database, in production order, and return the sink counters.

        Call it after the measurement window. It runs once; a second call raises. The database is created by this call
        (nothing exists at `db_path` before it) and is closed when the call returns, so it can be copied right away.
        """
        with self._lock:
            if self._flushed:
                raise RuntimeError("the buffered telemetry was already flushed")
            if self._closed:
                raise RuntimeError("the buffered telemetry sink is closed")
            items = list(self._items)
            self._flushed = True
            self._disk_writes += 1
        sink = SQLiteTelemetrySink(db_path, unbounded=True)
        try:
            for kind, record in items:
                if kind == "request":
                    sink.record_request(record)
                elif kind == "shadow":
                    sink.record_shadow(record)
                elif kind == "rate_limit":
                    sink.record_rate_limit(record)
                else:
                    sink.record_output_sanitizer(record)
            sink.flush(timeout)
        finally:
            sink.close(timeout)
        counts = {
            "produced": sink.produced_count, "written": sink.written_count, "dropped": sink.dropped_count,
            "failed": sink.failed_count, "lost": sink.lost_count,
        }
        with self._lock:
            self._flush_counts = counts
            self._items.clear()
        return dict(counts)
