"""Step 7A.4b, audit F-9 (Pre-Live item 5): E1 shadow layer verdicts cannot poison E2, E3 or E5.

The IP-5 layer-verdict key holds the layer version, and the L2 and L3 versions hash the threshold and the scan mode
(`early-stop` in an active gateway, `all-windows` in a shadow one). These tests open a real gateway in each mode over one
SQLite cache file, which is the worst case (the default is a file per experiment), and read the rows back.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from harness.gateway import GatewaySpec, default_cache_db
from tests.test_harness_runners import make_opener, world  # noqa: F401 - `world` is a fixture

PROMPT = "What is the capital of France?"


def layer_rows(path: Path) -> dict[str, int]:
    conn = sqlite3.connect(path)
    try:
        return dict(conn.execute("SELECT layer, COUNT(*) FROM layer_verdicts GROUP BY layer").fetchall())
    finally:
        conn.close()


def run_once(world, tmp_path, name, cache, *, experiment, spec, settings=None):  # noqa: F811
    opener = make_opener(world, tmp_path / name, experiment=experiment, cache_db=cache, settings_overrides=settings or {})

    async def go():
        async with opener(spec) as gw:
            response = await gw.post(PROMPT, trial_id=f"{name}-0")
            hits = dict(gw.runtime.cache.stats.hits)
            return response.status_code, hits

    return asyncio.run(go())


def test_an_e1_shadow_pass_leaves_rows_that_an_active_gateway_does_not_reuse_for_l2_and_l3(world, tmp_path):  # noqa: F811
    cache = tmp_path / "shared.sqlite3"
    _, hits = run_once(world, tmp_path, "e1", cache, experiment="e1", spec=GatewaySpec(mode="shadow_ingress_only", label="e1"))
    assert hits["layer_verdicts"] == 0
    after_e1 = layer_rows(cache)
    assert after_e1.get("L2", 0) >= 1 and after_e1.get("L3", 0) >= 1

    _, hits = run_once(world, tmp_path, "e2", cache, experiment="e2", spec=GatewaySpec(mode="eval", label="e2"))

    after_e2 = layer_rows(cache)
    # L1 has no threshold and no scan mode: its verdict may be shared. L2 and L3 were scored again under the active
    # gateway's own versions, so each gained a row instead of replaying the shadow row.
    assert after_e2["L2"] == after_e1["L2"] + 1 and after_e2["L3"] == after_e1["L3"] + 1
    assert hits["layer_verdicts"] <= 1  # at most the L1 row


def test_a_changed_threshold_is_a_different_layer_version_and_never_a_hit(world, tmp_path):  # noqa: F811
    cache = tmp_path / "thresholds.sqlite3"
    spec = GatewaySpec(mode="eval", label="thr")
    run_once(world, tmp_path, "a", cache, experiment="e2", spec=spec)
    before = layer_rows(cache)
    run_once(world, tmp_path, "b", cache, experiment="e2", spec=spec, settings={"L2_THRESHOLD": 0.97, "L3_THRESHOLD": 0.97})
    after = layer_rows(cache)
    assert after["L2"] == before["L2"] + 1 and after["L3"] == before["L3"] + 1


def test_the_same_active_gateway_does_hit_its_own_rows(world, tmp_path):  # noqa: F811
    cache = tmp_path / "same.sqlite3"
    spec = GatewaySpec(mode="eval", label="same")
    run_once(world, tmp_path, "a", cache, experiment="e2", spec=spec)
    before = layer_rows(cache)
    _, hits = run_once(world, tmp_path, "b", cache, experiment="e2", spec=spec)
    assert layer_rows(cache) == before and hits["layer_verdicts"] >= 1


def test_e1_has_its_own_default_cache_file_for_both_upstream_kinds():
    for upstream in ("stub", "groq"):
        assert default_cache_db(upstream, "e1").name == f"harness_cache_e1_{upstream}.sqlite3"
        assert all(default_cache_db(upstream, "e1") != default_cache_db(upstream, other) for other in ("e2", "e3", "e5"))

