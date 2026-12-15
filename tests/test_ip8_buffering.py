"""IP-8 (Step 7A.3, audit M-2): E4 buffers its server-side log in RAM during the measurement window and flushes after it.

`telemetry.memory_sink.BufferedMemoryTelemetrySink` holds every record in memory. While E4 requests are timed there is no
SQLite connection to the gateway log, no database file and no write; when the gateway closes, after the window, the buffer
is replayed into the normal `request_logs` table so the CLI archives it like any other server log. The tests below cover
the sink on its own and the E4 run end to end.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from contracts import Outcome, RequestLogRecord, TelemetrySink, canonical_hash
from contracts.layer_result import LayerResult
from harness import cli
from harness.e4_latency import E4Config, run_e4
from harness.gateway import GatewaySpec, MeasuredRunRefused
from harness.stub_upstream import StubUpstream
from telemetry.memory_sink import BufferedMemoryTelemetrySink
from telemetry.writer import SQLiteTelemetrySink
from tests.test_harness_runners import make_opener, run_cli, world  # noqa: F401 - `world` is a fixture


def _layer() -> LayerResult:
    return LayerResult(layer="L1", view="raw_view", per_window_scores=[0.1], overall_score=0.1, verdict="allow", latency_ms=1.0)


def _request(i: int) -> RequestLogRecord:
    return RequestLogRecord(
        timestamp_utc="2026-12-01T10:00:00Z", gateway_mode="eval", prompt_hash=canonical_hash({"p": i}), layer_results=(_layer(),),
        target_called=True, outcome=Outcome.SUCCESS, total_latency_ms=3.0,
    )


def _rows(path: Path, table: str = "request_logs") -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()


# The sink on its own


def test_buffered_sink_is_a_telemetry_sink_and_touches_no_disk_before_the_flush(tmp_path):
    sink = BufferedMemoryTelemetrySink()
    assert isinstance(sink, TelemetrySink) and sink.healthy
    db = tmp_path / "logs" / "vault.db"
    for i in range(25):
        sink.record_request(_request(i))
    assert sink.buffered_count == sink.produced_count == 25 and sink.disk_writes == 0 and not sink.flushed
    sink.flush()  # the protocol flush is a no-op: only flush_to_sqlite writes
    assert sink.disk_writes == 0 and not db.exists() and not db.parent.exists()


def test_flush_to_sqlite_writes_every_row_in_order_and_balances_the_accounting(tmp_path):
    sink = BufferedMemoryTelemetrySink()
    for i in range(40):
        sink.record_request(_request(i))
    db = tmp_path / "vault.db"
    counts = sink.flush_to_sqlite(db)
    assert counts == {"produced": 40, "written": 40, "dropped": 0, "failed": 0, "lost": 0}
    assert counts["produced"] == counts["written"] + counts["dropped"] + counts["failed"] + counts["lost"]  # Rule 1
    assert sink.disk_writes == 1 and sink.flushed and sink.buffered_count == 0 and sink.flush_counts == counts
    assert _rows(db) == 40
    conn = sqlite3.connect(db)
    try:
        hashes = [r[0] for r in conn.execute("SELECT prompt_hash FROM request_logs ORDER BY id")]
    finally:
        conn.close()
    assert hashes == [canonical_hash({"p": i}) for i in range(40)]  # production order is preserved


def test_flush_runs_once_and_a_late_record_is_counted_as_dropped(tmp_path):
    sink = BufferedMemoryTelemetrySink()
    sink.record_request(_request(0))
    sink.flush_to_sqlite(tmp_path / "a.db")
    with pytest.raises(RuntimeError, match="already flushed"):
        sink.flush_to_sqlite(tmp_path / "b.db")
    sink.record_request(_request(1))  # the window is over: counted, never silently discarded
    assert sink.produced_count == 2 and sink.dropped_count == 1 and not (tmp_path / "b.db").exists()
    closed = BufferedMemoryTelemetrySink()
    closed.close()
    assert not closed.healthy
    with pytest.raises(RuntimeError, match="closed"):
        closed.flush_to_sqlite(tmp_path / "c.db")


def test_buffered_sink_validates_at_record_time_like_the_sqlite_sink(tmp_path):
    sink = BufferedMemoryTelemetrySink()
    with pytest.raises(TypeError):
        sink.record_request({"not": "a record"})  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        sink.record_rate_limit({"timestamp_utc": "x"})
    with pytest.raises((TypeError, ValueError)):
        sink.record_output_sanitizer({"timestamp_utc": "x"})
    assert sink.produced_count == 0 and sink.disk_writes == 0


# E4 end to end


def _spy_opener(inner, window: dict):
    """Wrap an opener: mark when the gateway body (the measurement window) is open and keep its handle."""

    @asynccontextmanager
    async def opener(spec):
        async with inner(spec) as gw:
            window["handles"].append(gw)
            window["open"] = True
            try:
                yield gw
            finally:
                window["open"] = False

    return opener


def test_e4_makes_zero_sqlite_connections_during_the_window_and_every_row_is_readable_after_it(world, tmp_path, monkeypatch):  # noqa: F811
    inner = make_opener(world, tmp_path, stub=StubUpstream(delay_ms=0), experiment="e4")
    window: dict = {"open": False, "handles": []}
    connects: list[tuple[str, bool]] = []
    real_connect = sqlite3.connect

    def spying_connect(database, *args, **kwargs):
        connects.append((str(database), window["open"]))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spying_connect)
    cfg = E4Config(seed=3, policies=("P-degrade", "P-open"), concurrency=(1, 3), classes=("short_benign", "attack_l1"),
                   requests_per_run=4, runs=2, warmup_requests=1, n_resamples=40, stub_delay_ms=0.0)
    results = asyncio.run(run_e4(_spy_opener(inner, window), cfg))

    log_paths = [str(p) for p in inner.log_paths]
    assert len(log_paths) == 2 and len(window["handles"]) == 2
    in_window = [c for c, during in connects if during and c in log_paths]
    assert any(c in log_paths and not during for c, during in connects), "the spy never saw the post-window flush: it measures nothing"
    assert in_window == [], f"SQLite was opened for the gateway log inside the measurement window: {in_window}"
    # after the window: the flush created each database and every buffered request is a readable row
    for gw, path in zip(window["handles"], inner.log_paths, strict=True):
        produced = len(gw.sink.records)
        assert produced > 0 and path.is_file()
        assert _rows(path) == produced
        assert gw.telemetry["disk_writes_before_flush"] == 0
        flushed = gw.telemetry["flushed"]
        assert flushed["produced"] == flushed["written"] == produced and flushed["dropped"] == flushed["failed"] == flushed["lost"] == 0
    telemetry = results["provenance"]["telemetry"]
    assert telemetry["sink"] == "in_memory_buffer" and set(telemetry["by_policy"]) == {"P-degrade", "P-open"}
    for entry in telemetry["by_policy"].values():
        assert entry["window"]["disk_writes"] == 0 and entry["window"]["database_exists"] is False
        assert entry["window"]["records_buffered"] > 0 and entry["after_window"]["flushed"]["written"] == entry["window"]["records_buffered"]
    json.dumps(results)  # the telemetry block is report-ready


def test_e4_refuses_a_gateway_opened_with_the_sqlite_sink(world, tmp_path):  # noqa: F811
    opener = make_opener(world, tmp_path, stub=StubUpstream(delay_ms=0), experiment="e4")

    async def go() -> None:
        async with opener(GatewaySpec(mode="eval", label="e4_sqlite")):
            pass

    with pytest.raises(MeasuredRunRefused, match="in-memory"):
        asyncio.run(go())


def test_the_sqlite_sink_stays_the_default_for_every_other_experiment(world, tmp_path):  # noqa: F811
    opener = make_opener(world, tmp_path, stub=StubUpstream(delay_ms=0), experiment="e5")

    async def go() -> object:
        async with opener(GatewaySpec(mode="eval", label="e5_gateway")) as gw:
            assert gw.memory_sink is None and isinstance(gw.sink.inner, SQLiteTelemetrySink)
            return gw.telemetry

    assert asyncio.run(go()) == {}


def test_cli_e4_archives_the_flushed_log_and_the_report_records_the_buffering(world, tmp_path):  # noqa: F811
    opener = make_opener(world, tmp_path / "cli", stub=StubUpstream(delay_ms=0), experiment="e4")
    code, lines, out_dir = run_cli(world, tmp_path, ["e4", "--dev-slice"], opener=opener)
    assert code == 0, lines
    report = json.loads(next(out_dir.glob("e4_latency*.json")).read_text(encoding="utf-8"))
    assert report["results"]["provenance"]["telemetry"]["sink"] == "in_memory_buffer"
    archived = report["metadata"]["archived_log_paths"]
    assert archived and all(_rows(Path(p)) > 0 for p in archived)
