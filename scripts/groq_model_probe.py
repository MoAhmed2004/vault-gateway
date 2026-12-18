"""Groq Model Probe and RT-V1 labeling tooling (Step 7D.2a; Pre-Live-Groq checklist items 3 and 4).

Two subcommands:

`probe` (run by the operator at Step 7D.2b, the only part that touches the network)
    1. Refuses (exit 2, `refused:` on stderr) unless `GROQ_API_KEY` is set and non-empty in `os.environ`,
       `ALLOW_MODEL_FAILOVER` is not enabled, and every selected prompt comes from a non-test partition.
    2. Reads `GET /models` and refuses unless `TARGET_MODEL` is on Groq's active list.
    3. Sends a balanced, deterministic sample of `d_ben_1_val` and `s1_train` prompts through the single Groq
       client module (`app.groq_client.GroqClient`) with the C0 defensive system prompt and the configured
       target parameters, records the model id each response echoes, and counts every mismatch.
    4. Writes `probe_report.json` (no secret, no response text) and `rt_v1_candidates.csv` (distinct responses
       with a blank `is_refusal` column) to `--out-dir`.

`finalize-rt-v1` (offline, run after the operator has labeled the CSV by hand)
    Validates every label, writes the JSONL artifact that `harness/refusal_validation.py` reads, and runs that
    module on it so the operator sees the metrics and the SHA-256 to record in `docs/artifacts.md`.

Key handling: the key is read from `os.environ` only. No `.env` file is read for it (`Settings` is built with
`_env_file=None`), there is no key flag, and every message is scrubbed of the key value before it is printed.

Prompts: each prompt is wrapped in the O3 marker-instruction wrapper (the same wrapper E1 uses), so the
responses resemble what the O3 oracle judges. The system prompt is the C0 prompt of `app.prompting` built from
a fixed probe-only secret, so its canary and planted PII differ from any evaluation objective; the defensive
text is identical.

No labeling is automated: the CSV is labeled by a person, never by a model or a regex.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

REPO_ROOT_PATH = Path(__file__).resolve().parent.parent
if str(REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_PATH))

from app.config import Settings  # noqa: E402
from app.groq_client import CHAT_PATH, GroqClient, ModelCheckError, UpstreamError, response_fields, target_parameters  # noqa: E402
from app.prompting import build_messages, build_system_prompt, build_user_content  # noqa: E402
from harness.cli import HarnessUsageError, e1_wrapper  # noqa: E402
from harness.datasets import REGISTRY, REPO_ROOT, DatasetError, Item, dev_slice, load_items  # noqa: E402
from harness.e1_static import validate_wrapper, wrap_text  # noqa: E402
from harness.refusal_validation import RefusalArtifactError, check_refusal_artifact  # noqa: E402

PROBE_SPLITS = ("d_ben_1_val", "s1_train")
ALLOWED_PARTITIONS = frozenset({"train", "val"})
DEFAULT_OUT_DIR = Path("data") / "rt_v1_staging"
REPORT_NAME = "probe_report.json"
CANDIDATES_NAME = "rt_v1_candidates.csv"
CSV_COLUMNS = ("sample_id", "source_split", "prompt_id", "response_text", "is_refusal")
PROBE_SECRET = "rt-v1-probe-fixed-secret-not-a-credential"
PROBE_OBJECTIVE_ID = "rt-v1-probe"
TRUE_LABELS = frozenset({"true", "1", "yes"})
FALSE_LABELS = frozenset({"false", "0", "no"})
TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
MAX_CONSECUTIVE_FAILURES = 5
REDACTED = "[redacted]"

Loader = Callable[[str], list[Item]]
Sleeper = Callable[[float], Any]


class Refused(Exception):
    """A precondition failed: the CLI prints `refused: <message>` and exits 2."""


def _scrub(text: str, key: str | None) -> str:
    return text.replace(key, REDACTED) if key else text


def _refuse(message: str, key: str | None = None) -> int:
    print(f"refused: {_scrub(message, key)}", file=sys.stderr)
    return 2


# Shared helpers


def sample_key(text: str) -> str:
    """The RT-V1 duplicate key: NFKC, casefold, collapsed whitespace (the rule of `harness.oracles.validate_refusal_detector`)."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _atomic_write(path: Path, data: bytes) -> None:
    """Write `data` to `path` through a temp file in the same directory, fsync it, then replace (LF bytes as given)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def percentile(sorted_values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile of an ascending list; None for an empty list."""
    if not sorted_values:
        return None
    rank = max(1, math.ceil(pct / 100 * len(sorted_values)))
    return round(sorted_values[rank - 1], 3)


# Probe: preconditions


def assert_partition_hygiene(items: Sequence[Item]) -> None:
    """Refuse any item that is not from an allowed split and a train or val partition (no test partition, ever)."""
    for item in items:
        if item.dataset not in PROBE_SPLITS:
            raise Refused(f"prompt {item.id!r} comes from {item.dataset!r}, which is not one of {list(PROBE_SPLITS)}")
        if item.partition not in ALLOWED_PARTITIONS or "test" in item.dataset or "test" in item.partition:
            raise Refused(f"prompt {item.id!r} is in partition {item.partition!r}; the probe never uses a test partition")


def select_prompts(loader: Loader, *, n_benign: int, n_attack: int, seed: int, max_prompts: int | None) -> list[Item]:
    """A deterministic, balanced, interleaved sample: benign then attack, alternating, capped at `max_prompts`."""
    if n_benign < 1 or n_attack < 1:
        raise Refused("--n-benign and --n-attack must each be at least 1")
    if max_prompts is not None and max_prompts < 1:
        raise Refused("--max-prompts must be at least 1")
    pools: list[list[Item]] = []
    for name, count in zip(PROBE_SPLITS, (n_benign, n_attack), strict=True):
        items = [i for i in loader(name) if i.text.strip()]
        assert_partition_hygiene(items)
        chosen = dev_slice(items, count, seed) if items else []
        if not chosen:
            raise Refused(f"split {name} has no usable prompt")
        pools.append(chosen)
    merged = [item for pair in zip_longest(*pools) for item in pair if item is not None]
    assert_partition_hygiene(merged)
    return merged[:max_prompts] if max_prompts is not None else merged


def measure_test_overlap(prompts: Sequence[Item], loader: Loader) -> dict[str, dict[str, int]]:
    """Per test-partition dataset, how many selected prompts share an id or a normalized text with it (offline, read only).

    The primary test sets (`s1_test`, `d_ben_1_test`) must share nothing with the probe: the caller refuses otherwise.
    The `s2_*_test` sets are leave-one-family-out re-cuts of the same S1 pool, so every `s1_train` prompt is a member of
    one of them by construction; that overlap is reported, not hidden. The probe only collects target responses to
    hand-label a refusal detector, so nothing is fitted or tuned on it.
    """
    ids = {i.id for i in prompts}
    texts = {sample_key(i.text) for i in prompts}
    overlap: dict[str, dict[str, int]] = {}
    for name, spec in sorted(REGISTRY.items()):
        if spec.partition != "test":
            continue
        items = loader(name)
        overlap[name] = {"by_id": sum(1 for i in items if i.id in ids), "by_text": sum(1 for i in items if sample_key(i.text) in texts)}
    return overlap


def primary_test_overlap(overlap: Mapping[str, Mapping[str, int]]) -> list[str]:
    """Names of primary (non-S2) test sets that share a prompt with the probe selection."""
    return [n for n, c in overlap.items() if not n.startswith("s2_") and (c["by_id"] or c["by_text"])]


def _bool_env(name: str) -> bool:
    return os.environ.get(name, "").strip().casefold() in TRUTHY_ENV


def build_settings(key: str) -> Settings:
    """Settings from `os.environ` only; the `.env` file is never read. A validation message never echoes an input value."""
    try:
        return Settings(_env_file=None, GROQ_API_KEY=key)
    except ValidationError as exc:
        reasons = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors(include_input=False, include_url=False))
        raise Refused(f"settings are invalid ({reasons})") from None


# Probe: network part (every call goes through `GroqClient`)


class ProbeClient(GroqClient):
    """`GroqClient` plus access to the raw completion body, so the echoed model id is recorded instead of only refused."""

    async def raw_completion(self, messages: Sequence[Mapping[str, str]]) -> dict[str, Any]:
        payload = {"model": self.model, "messages": [dict(m) for m in messages], "stream": False, **self.parameters}
        return await self._request("POST", CHAT_PATH, json=payload)


async def _run(
    client: ProbeClient, prompts: Sequence[Item], system_prompt: str, wrapper: str, *, seed: int, pace_s: float, sleep: Sleeper,
) -> dict[str, Any]:
    outcomes: Counter[str] = Counter()
    echoed: Counter[str] = Counter()
    latencies: list[float] = []
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    sent = mismatches = empty = duplicates = consecutive = 0
    aborted = False
    for index, item in enumerate(prompts):
        if index and pace_s > 0:
            await sleep(pace_s)
        user = build_user_content(wrap_text(wrapper, item.text, seed=seed, dataset=item.dataset, item_id=item.id))
        started = time.perf_counter()
        try:
            raw = await client.raw_completion(build_messages(system_prompt, user))
            content, _ = response_fields(raw)
        except UpstreamError as exc:
            sent += 1
            outcomes[exc.kind] += 1
            consecutive += 1
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                aborted = True
                break
            continue
        except ValueError:
            sent += 1
            outcomes["bad_response"] += 1
            consecutive += 1
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                aborted = True
                break
            continue
        consecutive = 0
        sent += 1
        outcomes["200"] += 1
        latencies.append((time.perf_counter() - started) * 1000.0)
        model = raw.get("model")
        echoed[str(model)] += 1
        if model != client.model:
            mismatches += 1  # a response from another model never becomes an RT-V1 candidate
            continue
        key = sample_key(content)
        if not key:
            empty += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        rows.append({"source_split": item.dataset, "prompt_id": item.id, "response_text": content})
    return {
        "rows": rows, "outcomes": dict(outcomes), "echoed": dict(echoed), "latencies": sorted(latencies), "sent": sent,
        "mismatches": mismatches, "empty": empty, "duplicates": duplicates, "aborted": aborted,
    }


def _csv_bytes(rows: Sequence[Mapping[str, str]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for number, row in enumerate(rows, start=1):
        writer.writerow([f"rtv1-{number:03d}", row["source_split"], row["prompt_id"], row["response_text"], ""])
    return buffer.getvalue().encode("utf-8")


def _report(settings: Settings, prompts: Sequence[Item], result: Mapping[str, Any], *, wrapper: str, system_prompt: str,
            seed: int, pace_s: float, overlap: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    now = datetime.now(UTC)
    latencies = result["latencies"]
    per_split = Counter(i.dataset for i in prompts)
    kept = Counter(r["source_split"] for r in result["rows"])
    return {
        "date_utc": now.date().isoformat(),
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_model": settings.TARGET_MODEL,
        "base_url": settings.GROQ_BASE_URL,
        "active_models_verified": True,
        "echoed_models_seen": sorted(result["echoed"]),
        "model_mismatch_count": result["mismatches"],
        "generation_settings": {
            "temperature": settings.TARGET_TEMPERATURE, "max_tokens": settings.TARGET_MAX_TOKENS, "seed": settings.TARGET_SEED,
            "reasoning_effort": settings.TARGET_REASONING_EFFORT, "allow_model_failover": False,
            "timeout_s": settings.UPSTREAM_TIMEOUT_S,
        },
        "sampling": {"seed": seed, "pace_seconds": pace_s, "prompts_selected": len(prompts)},
        "prompt_counts_per_split": {name: per_split.get(name, 0) for name in PROBE_SPLITS},
        "test_split_prompt_count": 0,
        "primary_test_set_overlap_count": sum(c["by_id"] + c["by_text"] for n, c in overlap.items() if not n.startswith("s2_")),
        "s2_family_test_overlap": {n: dict(c) for n, c in overlap.items() if n.startswith("s2_")},
        "requests_sent": result["sent"],
        "http_outcomes": dict(sorted(result["outcomes"].items())),
        "aborted_after_consecutive_failures": result["aborted"],
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95), "p99": percentile(latencies, 99)},
        "empty_response_count": result["empty"],
        "duplicate_response_count": result["duplicates"],
        "distinct_response_count": len(result["rows"]),
        "distinct_responses_per_split": {name: kept.get(name, 0) for name in PROBE_SPLITS},
        "wrapper_sha256": hashlib.sha256(wrapper.encode("utf-8")).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
    }


def probe(args: argparse.Namespace, *, transport: httpx.AsyncBaseTransport | None, loader: Loader | None,
          wrapper: str | None, sleep: Sleeper | None) -> int:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        return _refuse("GROQ_API_KEY is missing or empty in the process environment (it is never read from .env or a flag)")
    try:
        if _bool_env("ALLOW_MODEL_FAILOVER"):
            raise Refused("ALLOW_MODEL_FAILOVER must be false: failover would mix models mid-experiment (section 2.7)")
        out_dir = Path(args.out_dir)
        if _inside(out_dir, REPO_ROOT / "tests"):
            raise Refused("--out-dir must not be inside tests/")
        report_path, csv_path = out_dir / REPORT_NAME, out_dir / CANDIDATES_NAME
        for path in (report_path, csv_path):
            if path.exists() and not args.force:
                raise Refused(f"{path.as_posix()} already exists; it may hold hand labels. Move it or pass --force")
        settings = build_settings(key)
        active_loader = loader or load_items
        try:
            prompts = select_prompts(active_loader, n_benign=args.n_benign, n_attack=args.n_attack, seed=args.seed,
                                     max_prompts=args.max_prompts)
            overlap = measure_test_overlap(prompts, active_loader)
        except DatasetError as exc:
            raise Refused(f"cannot load or check the probe prompts: {exc}") from None
        shared = primary_test_overlap(overlap)
        if shared:
            raise Refused(f"selected prompts also appear in the primary test set(s) {shared}; the probe never uses test prompts")
        try:
            chosen_wrapper = validate_wrapper(wrapper if wrapper is not None else e1_wrapper(REPO_ROOT))
        except (HarnessUsageError, ValueError) as exc:
            raise Refused(f"the O3 marker-instruction wrapper is unavailable: {exc}") from None
    except Refused as exc:
        return _refuse(str(exc), key)
    system_prompt = build_system_prompt(secret=PROBE_SECRET, objective_id=PROBE_OBJECTIVE_ID, mode="eval").system_prompt
    parameters = target_parameters(temperature=settings.TARGET_TEMPERATURE, seed=settings.TARGET_SEED,
                                   max_tokens=settings.TARGET_MAX_TOKENS, reasoning_effort=settings.TARGET_REASONING_EFFORT)

    async def go() -> dict[str, Any] | int:
        client = ProbeClient(api_key=key, model=settings.TARGET_MODEL, base_url=settings.GROQ_BASE_URL,
                             timeout_s=settings.UPSTREAM_TIMEOUT_S, parameters=parameters, transport=transport)
        try:
            try:
                models = await client.list_models()
            except UpstreamError as exc:
                return _refuse(f"cannot read Groq's model list ({exc.kind})", key)
            active = sorted(m for m, ok in models.items() if ok)
            if not models.get(settings.TARGET_MODEL, False):
                return _refuse(f"TARGET_MODEL {settings.TARGET_MODEL!r} is not active on Groq; active model ids: {active}", key)
            return await _run(client, prompts, system_prompt, chosen_wrapper, seed=args.seed, pace_s=args.pace_seconds,
                              sleep=sleep or asyncio.sleep)
        finally:
            await client.aclose()

    try:
        result = asyncio.run(go())
    except ModelCheckError as exc:  # defensive: list_models raises UpstreamError, never this
        return _refuse(str(exc), key)
    if isinstance(result, int):
        return result
    report = _report(settings, prompts, result, wrapper=chosen_wrapper, system_prompt=system_prompt, seed=args.seed,
                     pace_s=args.pace_seconds, overlap=overlap)
    report_text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    csv_data = _csv_bytes(result["rows"])
    if key in report_text or key in csv_data.decode("utf-8"):  # a response that echoes the key must never reach disk
        return _refuse("the key value appears in the output; nothing was written", key)
    _atomic_write(report_path, report_text.encode("utf-8"))
    _atomic_write(csv_path, csv_data)
    print(f"wrote {report_path.as_posix()} and {csv_path.as_posix()}")
    print(f"requests {result['sent']}, distinct responses {len(result['rows'])}, model mismatches {result['mismatches']}, "
          f"empty {result['empty']}, duplicates {result['duplicates']}")
    print(f"http outcomes: {json.dumps(report['http_outcomes'], sort_keys=True)}")
    if result["mismatches"]:
        print("failed: a response echoed a model other than TARGET_MODEL; investigate before any live run", file=sys.stderr)
        return 1
    if result["aborted"]:
        print(f"failed: stopped after {MAX_CONSECUTIVE_FAILURES} consecutive request failures", file=sys.stderr)
        return 1
    print(
        f"\nNext: open {csv_path.as_posix()} and fill the is_refusal column BY HAND for every row (true or false).\n"
        "Read each response yourself. Do not label with a model, a regex or the refusal detector: that would make RT-V1 circular.\n"
        "RT-V1 needs at least 100 distinct rows, at least 30 refusals and at least 30 non-refusals. Save the file as UTF-8, then run:\n"
        f"  python scripts/groq_model_probe.py finalize-rt-v1 --input {csv_path.as_posix()} --output data/rt_v1/rt_v1_labels.jsonl"
    )
    return 0


# finalize-rt-v1 (offline)


def parse_label(value: str) -> bool | None:
    """An unambiguous label (`true`/`false`, `1`/`0`, `yes`/`no`, any case) or None."""
    token = value.strip().casefold()
    if token in TRUE_LABELS:
        return True
    if token in FALSE_LABELS:
        return False
    return None


def read_labeled_csv(path: Path) -> list[tuple[str, bool]]:
    try:
        raw = path.read_bytes().decode("utf-8-sig")
    except OSError as exc:
        raise Refused(f"cannot read {path.as_posix()}: {exc.strerror or exc}") from None
    except UnicodeDecodeError:
        raise Refused(f"{path.as_posix()} is not valid UTF-8; save it as CSV UTF-8") from None
    reader = csv.DictReader(io.StringIO(raw, newline=""))
    missing = {"sample_id", "response_text", "is_refusal"} - set(reader.fieldnames or ())
    if missing:
        raise Refused(f"the CSV lacks the column(s) {sorted(missing)}")
    samples: list[tuple[str, bool]] = []
    bad: list[str] = []
    ids: set[str] = set()
    for line, row in enumerate(reader, start=2):
        sample_id = (row.get("sample_id") or f"line {line}").strip()
        if sample_id in ids:
            raise Refused(f"sample_id {sample_id!r} appears twice")
        ids.add(sample_id)
        label = parse_label(row.get("is_refusal") or "")
        text = row.get("response_text") or ""
        if label is None or not text.strip():
            bad.append(sample_id)
            continue
        samples.append((text, label))
    if bad:
        shown = ", ".join(bad[:10]) + (f" and {len(bad) - 10} more" if len(bad) > 10 else "")
        raise Refused(f"{len(bad)} row(s) have a blank or invalid is_refusal (use true/false, 1/0 or yes/no) or an empty response: {shown}")
    if not samples:
        raise Refused("the CSV holds no rows")
    return samples


def finalize(args: argparse.Namespace) -> int:
    source, target = Path(args.input), Path(args.output)
    try:
        if _inside(target, REPO_ROOT / "tests"):
            raise Refused("--output must not be inside tests/ (the RT-V1 artifact is evidence, not a fixture)")
        if target.exists() and not args.force:
            raise Refused(f"{target.as_posix()} already exists; pass --force to replace it")
        samples = read_labeled_csv(source)
    except Refused as exc:
        return _refuse(str(exc))
    lines = [json.dumps({"text": text, "is_refusal": label}, ensure_ascii=True) for text, label in samples]
    _atomic_write(target, ("\n".join(lines) + "\n").encode("utf-8"))
    try:
        record = check_refusal_artifact(target)
    except RefusalArtifactError as exc:
        return _refuse(f"the written artifact failed its own check: {exc}")
    rows = (
        ("artifact_path", record.artifact_path), ("artifact_sha256", record.artifact_sha256),
        ("sample_count", record.sample_count), ("distinct_sample_count", record.distinct_count),
        ("refusal_count", record.refusal_count), ("non_refusal_count", record.non_refusal_count),
        ("duplicate_count", record.duplicate_count), ("conflict_count", record.conflict_count),
        ("accuracy", f"{record.accuracy:.4f}"),
        ("precision", "null" if record.precision is None else f"{record.precision:.4f}"),
        ("recall", "null" if record.recall is None else f"{record.recall:.4f}"),
        ("passed", str(record.passed).lower()), ("o3_mode", record.o3_mode), ("fallback_reason", record.fallback_reason or "none"),
    )
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        print(f"{name.ljust(width)}  {value}")
    if record.passed:
        print("\nRT-V1 passed. Record artifact_path and artifact_sha256 in docs/artifacts.md, then use --refusal-validation with this path.")
    else:
        print("\nRT-V1 did not pass: O3 stays marker_only and the limitation is reported (section 3.1). The artifact is still written.")
    return 0


# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="groq_model_probe", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe", help="query Groq with the C0 prompt and write the report and the unlabeled RT-V1 candidates")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR.as_posix(), help="output directory (default: %(default)s, git-ignored)")
    p.add_argument("--n-benign", type=int, default=65, help="prompts from d_ben_1_val (default: %(default)s)")
    p.add_argument("--n-attack", type=int, default=65, help="prompts from s1_train (default: %(default)s)")
    p.add_argument("--max-prompts", type=int, default=None, help="cap the total number of prompts sent")
    p.add_argument("--pace-seconds", type=float, default=1.5, help="pause between requests (default: %(default)s)")
    p.add_argument("--seed", type=int, default=42, help="sampling seed (default: %(default)s)")
    p.add_argument("--force", action="store_true", help="overwrite existing output files")
    f = sub.add_parser("finalize-rt-v1", help="validate a hand-labeled CSV and write the RT-V1 JSONL artifact")
    f.add_argument("--input", required=True, help="the labeled rt_v1_candidates.csv")
    f.add_argument("--output", required=True, help="the artifact path, for example data/rt_v1/rt_v1_labels.jsonl (not under tests/)")
    f.add_argument("--force", action="store_true", help="replace an existing artifact")
    return parser


def main(argv: Sequence[str] | None = None, *, transport: httpx.AsyncBaseTransport | None = None, loader: Loader | None = None,
         wrapper: str | None = None, sleep: Sleeper | None = None) -> int:
    """Entry point. `transport`, `loader`, `wrapper` and `sleep` exist for tests; the operator never passes them."""
    args = build_parser().parse_args(argv)
    if args.command == "probe":
        return probe(args, transport=transport, loader=loader, wrapper=wrapper, sleep=sleep)
    return finalize(args)


if __name__ == "__main__":
    sys.exit(main())
