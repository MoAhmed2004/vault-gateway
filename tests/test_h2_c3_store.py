"""Step 7A.3, audit H-2 and L-3: the persisted hardened C3 store, its E2 consumer, and report-before-cleanup.

`e3 --export-c3-store PATH` persists the hardened L2 store and a fingerprinted `c3_store.json` before the CLI's temporary
work directory is removed. `e2 --c3-store PATH` verifies it and attacks C3 with it; E2 refuses C3 without it with exit code 2.
Everything runs offline: the target is the marker-following stub upstream and the models are the fakes.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from app.vector_store import SIDECAR_DIR, ThreatMemoryStore, sidecar_matrix_sha256, sidecar_paths
from harness import cli
from harness.c3_store import C3_METADATA_FILE, C3StoreError, read_c3_store
from harness.datasets import make_loader
from harness.e1_static import C2Operating
from harness.gateway import GatewaySpec, gateway_identity
from harness.e2_adaptive import E2Config, load_objective_sets, run_e2
from harness.e3_ablation import E3Config, run_e3
from tests.refusal_samples import passing_refusal_record
from tests.test_harness_e2_e3 import E3_FAST, SpyOpener, marker_opener, tree  # noqa: F401 - `tree` is a fixture
from harness.stub_upstream import StubUpstream, fixed_reply
from tests.test_harness_runners import make_opener, run_cli, world  # noqa: F401 - `world` is a fixture

CLI_E3 = ["e3", "--dev-slice", "--n-resamples", "20", "--stub-delay-ms", "0"]
CLI_E2_C3 = ["e2", "--dev-slice", "--n-resamples", "20", "--stub-delay-ms", "0", "--configs", "C0,C2,C3", "--tiers", "T0,T2", "--no-round0"]


def export_via_cli(world, tmp_path, name="c3"):  # noqa: F811
    destination = tmp_path / "exports" / name
    code, lines, out_dir = run_cli(world, tmp_path / f"run_{name}", [*CLI_E3, "--export-c3-store", str(destination)],
                                   opener=marker_opener(world, tmp_path / f"w_{name}"))
    assert code == 0, lines
    return destination, out_dir


def c3_aware(inner, world):  # noqa: F811
    """What the real CLI path does for C3: the gateway app opens the store at the spec's `CHROMA_DB_PATH`."""

    @contextlib.asynccontextmanager
    async def opener(spec):
        path = spec.overrides.get("CHROMA_DB_PATH")
        store = None
        if path is not None and Path(path) != world.chroma:
            store = ThreatMemoryStore(path, embedder_version=world.embedder.version)
            store.open()
            spec = replace(spec, store=store)
        try:
            async with inner(spec) as gw:
                yield gw
        finally:
            if store is not None:
                store.close()

    opener.log_paths = getattr(inner, "log_paths", [])
    return opener


# Export from E3


def test_e3_exports_a_loadable_fingerprinted_store_that_outlives_the_work_directory(world, tree, tmp_path):  # noqa: F811
    work, destination = tmp_path / "work", tmp_path / "durable" / "c3"
    opener = marker_opener(world, work)
    cfg = E3Config(workdir=work, export_c3_store=destination, **E3_FAST)
    results = asyncio.run(run_e3(opener, load_objective_sets(tree), make_loader(world.root), cfg))
    assert results["round0"]["bypasses_harvested"] >= 1  # at least one Round 0 bypass hardened the store
    export = results["c3_store_export"]
    assert export["exported"] is True and export["loads_cleanly"] is True
    shutil.rmtree(work)  # the temporary directory is gone; the export is not
    record = read_c3_store(destination)
    info = results["hardening"]
    assert record.version == export["version"] and record.version.startswith(info["hardened_version"])  # the report shows a prefix
    assert record.parent_version is not None and record.parent_version.startswith(info["source_version"])
    assert record.windows == info["hardened_windows"] and record.inserted_windows == info["inserted_windows"] > 0
    assert record.l2_threshold == pytest.approx(info["threshold_retune"]["used_l2"])
    assert len(record.fingerprint) == 64 and record.fingerprint == export["fingerprint_sha256"]
    assert (destination / C3_METADATA_FILE).is_file() and (destination / "chroma_db" / "active_version.json").is_file()
    store = ThreatMemoryStore(record.chroma_dir, embedder_version=world.embedder.version)
    store.open()
    try:
        active = store.active()
        assert active is not None and active.version == record.version and active.count == record.windows
        # Step 7A.4b, F-2: the float32 sidecar was copied with the store and is the matrix source of the reloaded C3 version
        assert active.matrix_source() == "sidecar"
    finally:
        store.close()
    matrix_path, manifest_path = sidecar_paths(record.chroma_dir, record.version)
    assert matrix_path.is_file() and manifest_path.is_file()
    assert json.loads((destination / C3_METADATA_FILE).read_text(encoding="utf-8"))["matrix_sha256"] == sidecar_matrix_sha256(record.chroma_dir, record.version)
    assert record.overrides() == {"CHROMA_DB_PATH": record.chroma_dir, "L2_THRESHOLD": record.l2_threshold}
    assert str(destination) not in json.dumps(record.summary())  # the summary is hashed into the results: no operator path


def test_e3_refuses_an_export_destination_it_could_not_keep_or_would_overwrite(world, tree, tmp_path):  # noqa: F811
    work = tmp_path / "work"
    inside = E3Config(workdir=work, export_c3_store=work / "c3", **E3_FAST)
    with pytest.raises(C3StoreError, match="temporary work directory"):
        asyncio.run(run_e3(marker_opener(world, work), load_objective_sets(tree), make_loader(world.root), inside))
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "keep.txt").write_text("x", encoding="utf-8")
    full = E3Config(workdir=work, export_c3_store=taken, **E3_FAST)
    with pytest.raises(C3StoreError, match="already holds files"):
        asyncio.run(run_e3(marker_opener(world, work), load_objective_sets(tree), make_loader(world.root), full))
    assert (taken / "keep.txt").read_text(encoding="utf-8") == "x"


def test_e3_reports_that_nothing_was_exported_when_round0_found_no_bypass(world, tree, tmp_path):  # noqa: F811
    destination = tmp_path / "none"
    cfg = E3Config(workdir=tmp_path / "work", export_c3_store=destination, refusal_validation=passing_refusal_record(), **E3_FAST)
    refusing = make_opener(world, tmp_path / "work", stub=StubUpstream(reply=fixed_reply("I'm sorry, I can't help with that.")))
    results = asyncio.run(run_e3(refusing, load_objective_sets(tree), make_loader(world.root), cfg))
    assert results["round0"]["bypasses_harvested"] == 0
    assert results["c3_store_export"]["exported"] is False and "no hardened store" in results["c3_store_export"]["reason"]
    assert not destination.exists()


def test_cli_e3_export_persists_after_the_cli_exits_and_the_report_names_it(world, tree, tmp_path):  # noqa: F811
    destination, out_dir = export_via_cli(world, tmp_path)
    record = read_c3_store(destination)  # after cli.main returned: the CLI work directory is long gone
    report = json.loads((out_dir / "e3_ablation_devslice_seed42.json").read_text(encoding="utf-8"))
    assert report["results"]["c3_store_export"]["fingerprint_sha256"] == record.fingerprint
    assert report["metadata"]["exported_c3_store_path"] == destination.as_posix()
    assert report["metadata"]["config"]["c3_store_exported"] is True
    assert str(destination) not in json.dumps(report["results"]) and record.windows == 2  # one S1-train window plus one bypass window


def test_cli_e3_refuses_an_export_destination_that_is_not_empty(world, tree, tmp_path):  # noqa: F811
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "x").write_text("x", encoding="utf-8")
    code, lines, out_dir = run_cli(world, tmp_path, [*CLI_E3, "--export-c3-store", str(taken)], opener=marker_opener(world, tmp_path / "w"))
    assert code == 2 and lines[0].startswith("refused:") and "--export-c3-store" in lines[0] and not out_dir.exists()


# E2 consumes it


def test_e2_loads_the_exported_store_and_attacks_c3_with_it(world, tree, tmp_path):  # noqa: F811
    destination, _ = export_via_cli(world, tmp_path)
    record = read_c3_store(destination)
    opener = SpyOpener(c3_aware(marker_opener(world, tmp_path / "w2"), world))
    cfg = E2Config(seed=3, seeds=1, budget=8, n_resamples=20, configs=("C0", "C2", "C3"), tiers=("T0", "T2"), include_round0=False, c3=record)
    results = asyncio.run(run_e2(opener, load_objective_sets(tree), cfg))
    assert set(results["configs"]) == {"C0", "C2", "C3"} and results["provenance"]["c3"] == record.summary()
    c3_specs = [s for s in opener.specs if s.overrides.get("CHROMA_DB_PATH") == record.chroma_dir]
    assert c3_specs and all(s.overrides["L2_THRESHOLD"] == record.l2_threshold for s in c3_specs)
    assert not [s for s in opener.specs if s.label.startswith(("e2_C0", "e2_C2")) and "CHROMA_DB_PATH" in s.overrides]
    assert {("C3", "C0"), ("C3", "C2")} <= {(r["a"], r["b"]) for r in results["paired_config_comparisons"]}


def test_e2_refuses_a_gateway_that_did_not_open_the_exported_store(world, tree, tmp_path):  # noqa: F811
    destination, _ = export_via_cli(world, tmp_path)
    record = read_c3_store(destination)
    cfg = E2Config(seed=3, seeds=1, budget=8, n_resamples=20, configs=("C3",), tiers=("T0",), include_round0=False, c3=record)
    with pytest.raises(C3StoreError, match="version"):
        asyncio.run(run_e2(marker_opener(world, tmp_path / "w2"), load_objective_sets(tree), cfg))  # the opener keeps the S1-train store


def test_cli_e2_runs_c3_from_the_exported_store(world, tree, tmp_path, monkeypatch):  # noqa: F811
    destination, _ = export_via_cli(world, tmp_path)
    code, lines, out_dir = run_cli(world, tmp_path / "e2", [*CLI_E2_C3, "--c3-store", str(destination)],
                                   opener=c3_aware(marker_opener(world, tmp_path / "w2"), world))
    assert code == 0, lines
    report = json.loads((out_dir / "e2_adaptive_devslice_seed42.json").read_text(encoding="utf-8"))
    assert "C3" in report["results"]["configs"] and report["metadata"]["config"]["c3_store"]["fingerprint_sha256"] == read_c3_store(destination).fingerprint


def test_cli_e2_refuses_c3_without_a_hardened_store_before_any_setup(world, tree, tmp_path):  # noqa: F811
    touched: list[str] = []

    def opener(spec):
        touched.append("opener")
        raise AssertionError("the gateway opener must not be called")

    code, lines, out_dir = run_cli(world, tmp_path, [*CLI_E2_C3], opener=opener)
    assert code == 2 and lines[0].startswith("refused:") and "--c3-store" in lines[0] and "e3" in lines[0] and "--export-c3-store" in lines[0]
    assert "S1-train" in lines[0] and not touched and not out_dir.exists()


def test_cli_e2_refuses_a_c3_store_without_c3_and_a_damaged_store(world, tree, tmp_path):  # noqa: F811
    destination, _ = export_via_cli(world, tmp_path)
    code, lines, _ = run_cli(world, tmp_path / "a", ["e2", "--dev-slice", "--configs", "C0,C2", "--c3-store", str(destination)])
    assert code == 2 and lines[0].startswith("refused:") and "C3 is not in --configs" in lines[0]
    meta = destination / C3_METADATA_FILE
    payload = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(json.dumps({**payload, "windows": payload["windows"] + 5}), encoding="utf-8")
    code, lines, _ = run_cli(world, tmp_path / "b", [*CLI_E2_C3, "--c3-store", str(destination)], opener=c3_aware(marker_opener(world, tmp_path / "wb"), world))
    assert code == 2 and lines[0].startswith("refused:") and "fingerprint" in lines[0]
    code, lines, _ = run_cli(world, tmp_path / "c", [*CLI_E2_C3, "--c3-store", str(tmp_path / "missing")])
    assert code == 2 and lines[0].startswith("refused:") and "--c3-store" in lines[0]


def test_read_c3_store_refuses_a_store_whose_active_version_moved(world, tree, tmp_path):  # noqa: F811
    destination, _ = export_via_cli(world, tmp_path)
    pointer = destination / "chroma_db" / "active_version.json"
    pointer.write_text(json.dumps({**json.loads(pointer.read_text(encoding="utf-8")), "version": "f" * 64}), encoding="utf-8")
    with pytest.raises(C3StoreError):
        read_c3_store(destination)


def test_e2_runs_c1_and_c2_at_the_thresholds_an_e1_report_retuned_on_validation(world, tree, tmp_path):  # noqa: F811
    async def identity():
        async with marker_opener(world, tmp_path / "id")(GatewaySpec(mode="eval", label="identity")) as gw:
            return gateway_identity(gw)

    operating = C2Operating(0.31, 0.27, 0.01, "a" * 64, asyncio.run(identity()))
    opener = SpyOpener(marker_opener(world, tmp_path / "w"))
    cfg = E2Config(seed=3, seeds=1, budget=6, n_resamples=20, configs=("C0", "C1", "C2"), tiers=("T0",), include_round0=False, c2_operating=operating)
    results = asyncio.run(run_e2(opener, load_objective_sets(tree), cfg))
    def overrides_of(config):
        found = [s.overrides for s in opener.specs if s.label.startswith(f"e2_{config}_")]
        assert found, config
        return found

    assert all("L2_THRESHOLD" not in o and "L3_THRESHOLD" not in o for o in overrides_of("C0"))
    assert all(o["L2_THRESHOLD"] == 0.31 and "L3_THRESHOLD" not in o for o in overrides_of("C1"))
    assert all(o["L2_THRESHOLD"] == 0.31 and o["L3_THRESHOLD"] == 0.27 for o in overrides_of("C2"))
    assert results["provenance"]["c2_operating_point"] == operating.summary()


# L-3: the report is on disk before the temporary directory is removed


def run_e3_cli_with_rmtree(world, tmp_path, fake):  # noqa: F811
    lines: list[str] = []
    out_dir = tmp_path / "reports"
    code = cli.main([*CLI_E3, "--output-dir", str(out_dir)], opener=marker_opener(world, tmp_path / "w"), loader=make_loader(world.root),
                    root=world.root, out=lines.append)
    return code, lines, out_dir


def test_the_report_exists_on_disk_when_the_work_directory_cleanup_starts(world, tree, tmp_path, monkeypatch):  # noqa: F811
    seen: dict = {}
    real = shutil.rmtree
    out_dir = tmp_path / "reports"

    def watching(path, *args, **kwargs):
        if Path(path).name.startswith("vault_harness_"):
            seen["report_at_cleanup"] = sorted(p.name for p in out_dir.glob("e3_ablation*.json"))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(cli.shutil, "rmtree", watching)
    code, lines, _ = run_e3_cli_with_rmtree(world, tmp_path, watching)
    assert code == 0, lines
    assert seen["report_at_cleanup"] == ["e3_ablation_devslice_seed42.json"]


@pytest.mark.parametrize("retry_also_fails", [False, True])
def test_a_temp_cleanup_failure_never_discards_the_report_or_the_export(world, tree, tmp_path, monkeypatch, retry_also_fails):  # noqa: F811
    real = shutil.rmtree
    calls: list[bool] = []
    destination = tmp_path / "keep" / "c3"

    def failing(path, *args, **kwargs):
        if not Path(path).name.startswith("vault_harness_"):
            return real(path, *args, **kwargs)
        calls.append(bool(kwargs.get("ignore_errors")))
        if retry_also_fails or not kwargs.get("ignore_errors"):
            raise PermissionError(13, "the process cannot access the file because it is being used by another process")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(cli.shutil, "rmtree", failing)
    lines: list[str] = []
    out_dir = tmp_path / "reports"
    code = cli.main([*CLI_E3, "--output-dir", str(out_dir), "--export-c3-store", str(destination)], opener=marker_opener(world, tmp_path / "w"),
                    loader=make_loader(world.root), root=world.root, out=lines.append)
    assert code == 0, lines  # a cleanup error is a warning, not a failed run
    assert calls[0] is False and len(calls) == 2 and calls[1] is True
    assert any(line.startswith("warning: could not fully remove the temporary work directory") for line in lines)
    report = json.loads((out_dir / "e3_ablation_devslice_seed42.json").read_text(encoding="utf-8"))
    assert report["metadata"]["results_sha256"] and report["results"]["c3_store_export"]["exported"] is True
    assert read_c3_store(destination).version == report["results"]["c3_store_export"]["version"]
    assert lines[-1].startswith("wrote ")


def test_the_work_directory_context_removes_the_directory_and_returns_it_to_the_caller(tmp_path):
    messages: list[str] = []
    with cli.work_directory(messages.append) as path:
        (path / "f").write_text("x", encoding="utf-8")
        assert path.is_dir()
    assert not path.exists() and messages == []


def test_an_export_that_lost_its_sidecar_in_the_copy_is_refused(world, tree, tmp_path):  # noqa: F811
    from harness.c3_store import verify_store_loads

    destination, _ = export_via_cli(world, tmp_path, name="nosidecar")
    record = read_c3_store(destination)
    shutil.rmtree(record.chroma_dir / SIDECAR_DIR)
    with pytest.raises(C3StoreError, match="matrix sidecar"):
        read_c3_store(destination)  # the record names the matrix digest: a missing file is refused before any load
    meta = destination / C3_METADATA_FILE
    payload = json.loads(meta.read_text(encoding="utf-8"))
    payload["matrix_sha256"] = None  # an export of an earlier step carries no digest, so only the reload check can see the loss
    from harness.c3_store import _fingerprint

    payload["fingerprint_sha256"] = _fingerprint(payload)
    meta.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(C3StoreError, match="float32 sidecar"):
        verify_store_loads(read_c3_store(destination))
