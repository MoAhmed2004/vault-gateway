"""Build the per-fold S2 L2 stores for E1 step (c) and E3 step (c) (Step 7A.3, audit H-2, spec sections 2.4 and 3.7).

Usage:
    python scripts/build_s2_l2_stores.py [--fold template|persuade|logic ...]
                                         [--output-template data/l2_stores/s2_folds/{fold}]
                                         [--replace] [--model-dir DIR] [--precision fp32|int8]

Each fold store is built from `s2_{f}_train` only, the leave-one-family-out training side of the S2 split: it never
holds an `s2_{f}_test` text and never starts from the S1-train store. The builder refuses a train side that shares an
id or a canonical text with the held-out side, and it refuses a destination that is, holds or sits inside the S1-train store, both the committed default and the configured
`CHROMA_DB_PATH` (or `--s1-store`). The
output is deterministic for a given embedder: texts are sorted by id, and the collection version is content-addressed.

Each fold directory receives `chroma_db/` (the ChromaDB store, git-ignored by the `chroma_db/` pattern) and
`fold_store.json` (fold, train ids hash, guard counts, active version, embedder version, fingerprint). The harness
(`harness.cli --s2-store-template`) verifies that record before it attaches the store to a gateway.
`data/l2_stores/` is git-ignored: the stores are derived data and are rebuilt from the dataset manifests.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import DEFAULT_MINILM_MODEL_DIR, Settings  # noqa: E402
from app.onnx_models import MiniLMEmbedder  # noqa: E402
from harness.datasets import make_loader  # noqa: E402
from harness.fold_stores import DEFAULT_FOLD_STORE_TEMPLATE, FAMILIES, FoldStoreError, build_fold_store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", action="append", choices=FAMILIES, help="family to build (repeat for several; default all three)")
    parser.add_argument("--output-template", default=DEFAULT_FOLD_STORE_TEMPLATE,
                        help=f"fold directory template with a {{fold}} placeholder (default {DEFAULT_FOLD_STORE_TEMPLATE})")
    parser.add_argument("--replace", action="store_true", help="rebuild a fold directory that already holds files")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MINILM_MODEL_DIR)
    parser.add_argument("--s1-store", type=Path, default=None,
                        help="the S1-train L2 store the gateway is configured with (default: CHROMA_DB_PATH from the environment); "
                             "a fold directory that is, holds or sits inside it, or inside the committed data/chroma_db, is refused")
    parser.add_argument("--precision", choices=("fp32", "int8"), default="fp32",
                        help="MiniLM graph; must equal the gateway's MINILM_MODEL_PRECISION")
    args = parser.parse_args(argv)

    families = tuple(args.fold) if args.fold else FAMILIES
    s1_store = args.s1_store if args.s1_store is not None else Settings().CHROMA_DB_PATH
    embedder = MiniLMEmbedder(args.model_dir, precision=args.precision)
    load = make_loader(REPO_ROOT)
    status = 0
    for family in families:
        directory = Path(args.output_template.format(fold=family))
        directory = directory if directory.is_absolute() else REPO_ROOT / directory
        try:
            payload = build_fold_store(family, load, embedder, directory, root=REPO_ROOT, replace=args.replace, s1_store=s1_store)
        except FoldStoreError as exc:
            print(f"refused: fold {family}: {exc}")
            status = 2
            continue
        print(f"fold {family}: version {payload['version']} windows {payload['windows']} -> {directory.as_posix()}")
    return status


if __name__ == "__main__":
    sys.exit(main())
