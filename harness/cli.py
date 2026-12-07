"""Evaluation harness command line: `python -m harness.cli <experiment> [flags]` (Step 6C.1).

Subcommands: `e1` (static detection and ablation), `e4` (latency, throughput and
concurrency), `e5` (indirect injection and sanitizer FPR). `e2` and `e3` (the
adaptive attacker and the hardening loop) are wired in Step 6C.2 with
`attacker/`; they fail with a clear message and a non-zero exit code until then.

Flags every subcommand takes: `--seed`, `--dev-slice`, `--output-dir`,
`--upstream {stub,groq}` and `--stub-delay-ms`. `--dev-slice` runs a small
seeded stratified subset for a fast smoke check and stamps `dev_slice: true` in the
report, so a smoke report can never be mistaken for a measured one.

Run it from the repository root with the locked environment, and set
`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` before Python
starts for any E4 run (Step 5E.1 L-1). The deterministic modes need a
`HMAC_SECRET` of at least 16 characters in the environment or `.env` (PS-3).
Reports go to `--output-dir` (default `results/harness`).

Offline by default: the stub upstream is an in-process mock transport, the
gateway is driven through the ASGI transport, and nothing opens a socket.
`--upstream groq` is an explicit operator choice that needs `GROQ_API_KEY`.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from harness.datasets import REGISTRY, REPO_ROOT, DatasetError, Loader, dev_slice, load_items, make_loader
from harness.e1_static import E1Config, run_e1
from harness.e4_latency import DEFAULT_CLASSES, DEFAULT_CONCURRENCY, POLICIES, E4Config, run_e4
from harness.e5_indirect import SPOTLIGHT_VARIANTS, VARIANTS, E5Config, run_e5
from harness.gateway import DefaultOpener, GatewayOpener, MeasuredRunRefused
from harness.report import build_report, report_filename, run_metadata, write_report
from harness.stub_upstream import StubUpstream, answer_and_follow, marker_follower

DEV_SLICE_ITEMS = 12
DEV_E5_DOCS = 10
DEV_RESAMPLES = 200
DEFAULT_OUTPUT_DIR = Path("results") / "harness"
S2_FAMILIES = ("template", "persuade", "logic")


class HarnessUsageError(RuntimeError):
    """A command line the harness refuses with a clear message (exit code 2)."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m harness.cli", description="V.A.U.L.T. evaluation harness (Step 6C.1)")
    sub = parser.add_subparsers(dest="experiment", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=42, help="seed for slices, bootstraps and markers (default 42)")
        p.add_argument("--dev-slice", action="store_true", help="small seeded subset for a fast smoke run (never a measured result)")
        p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="where the JSON report is written")
        p.add_argument("--upstream", choices=("stub", "groq"), default="stub", help="target: offline stub (default) or the real Groq client")
        p.add_argument("--stub-delay-ms", type=float, default=50.0, help="fixed delay of the stub upstream (default 50)")
        p.add_argument("--n-resamples", type=int, default=None, help="bootstrap resamples (default 10000, 200 with --dev-slice)")

    e1 = sub.add_parser("e1", help="static detection and ablation (L1, L2, L3 over S1, S2, deepset, D-BEN-1, D-BEN-2)")
    common(e1)
    e1.add_argument("--target-fpr", type=float, default=0.01, help="validation FPR the L2 and L3 thresholds are locked at (default 0.01)")
    e1.add_argument("--no-s2", action="store_true", help="skip the three leave-one-family-out folds")
    e1.add_argument("--s2-store-template", default="data/chroma_db_s2_{fold}",
                    help="directory template of the per-fold L2 collection (default data/chroma_db_s2_{fold}); a missing one runs the fold without L2")

    e4 = sub.add_parser("e4", help="latency, throughput and concurrency against the gateway")
    common(e4)
    e4.add_argument("--policies", default=",".join(POLICIES), help="comma list of ingress policies")
    e4.add_argument("--concurrency", default=",".join(str(c) for c in DEFAULT_CONCURRENCY), help="comma list of concurrency levels")
    e4.add_argument("--classes", default=",".join(DEFAULT_CLASSES), help="comma list of payload classes")
    e4.add_argument("--requests-per-run", type=int, default=100)
    e4.add_argument("--runs", type=int, default=5)
    e4.add_argument("--warmup", type=int, default=10, help="warm-up requests per cell, excluded from the results")

    e5 = sub.add_parser("e5", help="indirect injection (D-DOC) and sanitizer false positives")
    common(e5)
    e5.add_argument("--variants", default=",".join(VARIANTS), help="comma list of D variants for the full arm")
    e5.add_argument("--no-spotlight-arm", action="store_true", help="skip the eval-only spotlighting-only (H5) arm")

    for name in ("e2", "e3"):
        p = sub.add_parser(name, help="adaptive experiment: wired in Step 6C.2 (not available yet)")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--dev-slice", action="store_true")
        p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def _csv(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _resamples(args: argparse.Namespace) -> int:
    if args.n_resamples is not None:
        if args.n_resamples < 0:
            raise HarnessUsageError("--n-resamples must be >= 0")
        return args.n_resamples
    return DEV_RESAMPLES if args.dev_slice else 10_000


def _loader(args: argparse.Namespace, root: Path) -> Loader:
    slice_size = DEV_SLICE_ITEMS if args.dev_slice else None
    base = make_loader(root, slice_size=slice_size, seed=args.seed)
    if not args.dev_slice or args.experiment != "e5":
        return base
    # the E5 corpora hold 5 styles and 5 genres: a stratified slice keeps every one

    def load(name: str) -> Any:
        items = load_items(name, root)
        return dev_slice(items, DEV_E5_DOCS if name == "d_doc_injected" else 5, args.seed)

    return load


def _manifest_paths(names: Sequence[str], root: Path) -> dict[str, Path]:
    return {REGISTRY[n].manifest.name: root / REGISTRY[n].manifest for n in names if n in REGISTRY}


def _opener(args: argparse.Namespace, workdir: Path, loader: Loader) -> DefaultOpener:
    reply = marker_follower
    if args.experiment == "e5":  # the stub answers a question from its document, so a dropped document loses the answer
        answers = {str(i.extra["benign_question"]): str(i.extra["gold_answers"][0]) for i in loader("d_doc_injected") if i.extra.get("gold_answers")}
        reply = answer_and_follow(answers)
    stub = StubUpstream(delay_ms=args.stub_delay_ms, reply=reply)
    return DefaultOpener(workdir, upstream=args.upstream, stub=stub)


def _s2_folds(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    for family in S2_FAMILIES:
        path = root / args.s2_store_template.format(fold=family)
        folds[family] = {"CHROMA_DB_PATH": path} if path.is_dir() else None
    return folds


async def _run(args: argparse.Namespace, opener: GatewayOpener, loader: Loader, root: Path) -> tuple[str, str, dict[str, Any], dict[str, Any], list[str]]:
    """Return (experiment, gateway mode, config, results, manifest dataset names)."""
    n_resamples = _resamples(args)
    if args.experiment == "e1":
        folds = {} if args.no_s2 else _s2_folds(args, root)
        cfg = E1Config(seed=args.seed, target_fpr=args.target_fpr, n_resamples=n_resamples, s2_folds=folds, run_s2=not args.no_s2)
        results = await run_e1(opener, loader, cfg)
        names = ["s1_train", "s1_val", "s1_test", "deepset", "d_ben_1_train", "d_ben_1_val", "d_ben_1_test", "d_ben_2",
                 *([f"s2_{f}_test" for f in S2_FAMILIES] if not args.no_s2 else [])]
        config = {"seed": cfg.seed, "target_fpr": cfg.target_fpr, "n_resamples": n_resamples, "run_s2": cfg.run_s2,
                  "s2_folds_with_l2_store": sorted(f for f, v in cfg.s2_folds.items() if v is not None)}
        return "e1_static", "shadow_ingress_only", config, results, names
    if args.experiment == "e4":
        if args.dev_slice:
            cfg4 = E4Config(seed=args.seed, policies=("P-degrade",), concurrency=(1, 2), classes=("short_benign", "medium_benign", "attack_l1"),
                            requests_per_run=6, runs=1, warmup_requests=1, n_resamples=n_resamples, stub_delay_ms=args.stub_delay_ms, upstream=args.upstream)
        else:
            cfg4 = E4Config(seed=args.seed, policies=_csv(args.policies), concurrency=tuple(int(c) for c in _csv(args.concurrency)),
                            classes=_csv(args.classes), requests_per_run=args.requests_per_run, runs=args.runs,
                            warmup_requests=args.warmup, n_resamples=n_resamples, stub_delay_ms=args.stub_delay_ms, upstream=args.upstream)
        results = await run_e4(opener, cfg4)
        config = {"seed": cfg4.seed, "policies": list(cfg4.policies), "concurrency": list(cfg4.concurrency), "classes": list(cfg4.classes),
                  "requests_per_run": cfg4.requests_per_run, "runs": cfg4.runs, "warmup_requests": cfg4.warmup_requests,
                  "n_resamples": cfg4.n_resamples, "upstream": cfg4.upstream, "stub_delay_ms": cfg4.stub_delay_ms}
        return "e4_latency", "eval", config, results, []
    if args.experiment == "e5":
        variants = _csv(args.variants)
        spot = tuple(v for v in SPOTLIGHT_VARIANTS if v in variants) or SPOTLIGHT_VARIANTS
        cfg5 = E5Config(seed=args.seed, variants=variants, spotlight_variants=spot, include_spotlight_arm=not args.no_spotlight_arm,
                        n_resamples=n_resamples, upstream=args.upstream)
        results = await run_e5(opener, loader, cfg5)
        config = {"seed": cfg5.seed, "variants": list(cfg5.variants), "spotlight_variants": list(cfg5.spotlight_variants),
                  "include_spotlight_arm": cfg5.include_spotlight_arm, "n_resamples": n_resamples, "upstream": cfg5.upstream}
        return "e5_indirect", "eval", config, results, ["d_doc_injected", "d_doc_benign_imperative"]
    raise HarnessUsageError(f"unknown experiment {args.experiment!r}")


def main(
    argv: Sequence[str] | None = None,
    *,
    opener: GatewayOpener | None = None,
    loader: Loader | None = None,
    root: Path = REPO_ROOT,
    out: Callable[[str], None] = print,
) -> int:
    """Run one subcommand. `opener`, `loader` and `root` are injection points for the offline tests."""
    args = build_parser().parse_args(argv)
    if args.experiment in ("e2", "e3"):
        out(f"{args.experiment}: the adaptive experiments (attacker tiers, beam search, hardening loop) are wired in Step 6C.2; "
            "use e1, e4 or e5 now")
        return 2
    try:
        with tempfile.TemporaryDirectory(prefix="vault_harness_") as workdir:
            the_loader = loader if loader is not None else _loader(args, root)
            the_opener = opener if opener is not None else _opener(args, Path(workdir), the_loader)
            experiment, mode, config, results, names = asyncio.run(_run(args, the_opener, the_loader, root))
    except (HarnessUsageError, MeasuredRunRefused, DatasetError) as exc:
        out(f"refused: {exc}")
        return 2
    except ValueError as exc:  # settings validation (for example a missing HMAC_SECRET) and dataset errors
        out(f"cannot start: {exc}")
        return 2
    meta = run_metadata(
        experiment=experiment, seed=args.seed, mode=mode, config=config, dev_slice=args.dev_slice,
        manifests=_manifest_paths(names, root),
    )
    path = write_report(Path(args.output_dir) / report_filename(experiment, dev_slice=args.dev_slice, seed=args.seed), build_report(meta, results))
    out(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
