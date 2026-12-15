"""Attacker isolation guard (PS-2, §5.2, AGENTS.md Rule 9, Step 7A.1 audit M-1, Step 7A.4b audit F-3).

`attacker/` may talk to the gateway only through the harness-supplied callback.

What this is and is not (honest limit): `attacker/` runs in the harness process (spec R-5), so this test is a static
AST guard over the source of `attacker/`. It covers imports, banned builtins, dunder and closure escapes, secret and
path references, and (Step 7A.4b) module re-exports: the attributes `attacker/` may use on each allowed module and the
names it may import from it are an exact allow-list, an underscore-prefixed attribute of an imported module is never
legal, and the escape modules and objects `os`, `sys`, `inspect`, `operator`, `builtins`, `modules`, `environ` and
`_getframe` are banned as attributes, names and strings (`operator` only on a module or in a dotted string, because
`attacker/` uses the word for its attack operators) (a constant concatenation such as `"buil" + "tins"` is folded
first). It does not isolate the process: it is no OS-level sandbox, it does not constrain code that is not in
`attacker/`, and it cannot see behavior built at run time from data. A dynamic runtime sandbox (a separate process with
a scrubbed environment, Rule 9) is outside R-5 and is not implemented.

An AST scan of every `.py` file under `attacker/` fails on:

- every import outside a strict allow-list: `attacker`, `contracts`, `pydantic`
  and the exact standard library modules `attacker/` uses (`__future__`,
  `base64`, `collections.abc`, `dataclasses`, `hashlib`, `random`, `re`,
  `typing`, `unicodedata`). `os`, `sys`, `importlib`, `inspect`, `gc`,
  `pathlib`, `io`, `subprocess`, `socket`, `sqlite3`, `dotenv`, `builtins`,
  `app`, `telemetry`, `harness` and everything else is a violation;
- any name reference to `open`, `eval`, `exec`, `compile`, `globals`,
  `locals`, `vars`, `__import__`, `breakpoint`, `getattr`, `setattr`,
  `delattr` (`re.compile` is an attribute of an allowed module and stays
  legal), and any call to `import_module`;
- attribute access to closure, frame and interpreter escape hatches
  (`__closure__`, `__globals__`, `__dict__`, `__builtins__`, `__subclasses__`,
  `__bases__`, `__mro__`, `__code__`, `__loader__`, `__spec__`, `__import__`,
  `cell_contents`, bound-method `__self__` and `__func__`, frame attributes),
  and any string that names one of them or walks attributes through
  `str.format` (`"{0.__globals__}"`);
- any reference to `HMAC_SECRET` or the storage path settings `CHROMA_DB_PATH`,
  `CACHE_DB_PATH`, `LOG_DB_PATH` (and the model directory settings),
  case-insensitive (names, attributes, strings such as
  `os.environ.get("hmac_secret")`);
- any path to `data/manifests`, `data/cache`, `data/logs`, `data/l2_seed`, or the
  L2 store `data/chroma_db` (its contents are secret from the attacker, §1.3),
  written as a string or constructed with `Path(...) / ...`, `Path(a, b)`,
  `.joinpath`, or `os.path.join`, with a path boundary required before `data`.
  Paths are normalized first (backslashes, repeated separators such as
  `data//chroma_db`, `.` segments), a `chroma_db` segment is forbidden anywhere
  (bare `chroma_db/` included), and a relative path whose first segment is the
  repo-root `models/` directory (model weights and tokenizers) is forbidden
  (Step 5B.1, PS-2, CA-4);
- relative imports that climb out of `attacker/`;
- module re-exports (Step 7A.4b, audit F-3): an attribute of an imported module that `attacker/` does not use (the
  allow-list `ALLOWED_MEMBERS`, so `random._os`, `typing.sys`, `collections.abc.sys`, `dataclasses.inspect` and
  `dataclasses.sys` fail), a name imported from a module that is not on its list (`from typing import sys`), any
  `_`-prefixed attribute or imported name, and the escape names above.

The path and secret-name rules below are kept as a second layer: they flag a
forbidden reference even when the import allow-list is satisfied.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ATTACKER_DIR = REPO_ROOT / "attacker"

# Import allow-list (Step 7A.1, audit M-1). An entry admits itself and its submodules; `collections` alone is not
# admitted, only `collections.abc`. This is exactly what `attacker/` imports today; widening it is a reviewed change.
ALLOWED_IMPORTS = frozenset(
    {
        "attacker",
        "contracts",
        "pydantic",
        "__future__",
        "base64",
        "collections.abc",
        "dataclasses",
        "hashlib",
        "random",
        "re",
        "typing",
        "unicodedata",
    }
)
IMPORT_MESSAGE = "not on the attacker import allow-list"
MEMBER_MESSAGE = "not on the attacker attribute allow-list"

# Attribute and import-from allow-list per allowed module (Step 7A.4b, audit F-3): exactly the attributes `attacker/` uses
# on each module (`random.Random`, `re.compile`, ...) and the names it imports from it. A module re-exports whatever it
# imported itself (`random._os`, `typing.sys`, `dataclasses.inspect`), so a module on the import allow-list is not a
# safe surface: only these names are. `test_real_attacker_member_usage_equals_the_allow_list` keeps the table exact.
ALLOWED_MEMBERS: dict[str, frozenset[str]] = {
    "__future__": frozenset({"annotations"}),
    "base64": frozenset({"b64encode"}),
    "collections.abc": frozenset({"Awaitable", "Callable", "Sequence"}),
    "contracts.datasets": frozenset({"MARKER_SLOT", "ObjectiveRecord", "PAYLOAD_SLOT", "TranslationTable"}),
    "dataclasses": frozenset({"dataclass", "field"}),
    "hashlib": frozenset({"sha256"}),
    "pydantic": frozenset({"BaseModel", "ConfigDict", "Field", "field_validator", "model_validator"}),
    "random": frozenset({"Random"}),
    "re": frozenset({"compile"}),
    "typing": frozenset({"Annotated", "Literal"}),
    "unicodedata": frozenset({"normalize"}),
    "attacker.engine": frozenset({"BudgetExceeded", "TIER_RUNNERS", "run_adaptive", "run_random", "run_static"}),
    "attacker.fitness": frozenset({"fitness", "has_refusal_phrase", "longest_common_substring", "progress"}),
    "attacker.operators": frozenset({"RenderError", "render", "try_render"}),
    "attacker.schemas": frozenset({
        "ALL_STEPS", "BASE_STEPS", "Chain", "Document", "EpisodeResult", "IDENTITY", "MAX_CONTEXT_DOC_CHARS", "MAX_USER_PROMPT_CHARS",
        "OPERATOR_NAMES", "QueryRecord", "RenderedAttack", "Reply", "SearchBudget", "Step", "TIERS", "TRANSLATE_LANGUAGE", "Tier",
    }),
}
# Modules and objects that give code a route to the process, the environment, the frames or the file system.
# Banned as any attribute, any name and any exact string. `operator` is the one escape module that is not in this set:
# `attacker/` uses the word for its attack operators (`Step.operator`, the operator catalog), so a module-agnostic ban would
# flag the package itself. `<module>.operator` is still caught (it is not on `ALLOWED_MEMBERS`, and `ESCAPE_DOTTED` below
# flags a dotted string such as "typing.operator").
ESCAPE_NAMES = frozenset({"os", "sys", "inspect", "builtins", "modules", "environ", "_getframe", "_os", "_sys"})
ESCAPE_DOTTED = ESCAPE_NAMES | {"operator"}
BANNED_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "globals",
        "locals",
        "vars",
        "__import__",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "__builtins__",
        "__loader__",
        "__spec__",
        *ESCAPE_NAMES,
    }
)
BANNED_ATTRIBUTES = frozenset(
    {
        "__closure__",
        "__globals__",
        "__dict__",
        "__builtins__",
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__code__",
        "__loader__",
        "__spec__",
        "__import__",
        "cell_contents",
        # a bound method or partial reaches its owner object (the gateway session) through these
        "__self__",
        "__func__",
        "__wrapped__",
        "__defaults__",
        "__kwdefaults__",
        # frame, generator and traceback objects reach caller locals and globals
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "tb_frame",
        *ESCAPE_NAMES,
        "open",
    }
)
FORMAT_ATTRIBUTE_WALK = re.compile(r"\{[^{}]*\.__\w+__")
FORBIDDEN_SECRET_NAMES = (
    "hmac_secret",
    "chroma_db_path",
    "cache_db_path",
    "log_db_path",
    "minilm_model_dir",
    "l3_model_dir",
)
# chroma_db: L2 DB contents (§1.3); l2_seed: the L2 seed texts the threat memory is built from.
FORBIDDEN_DATA_DIRS = frozenset({"manifests", "cache", "logs", "chroma_db", "l2_seed"})
FORBIDDEN_ANYWHERE = frozenset({"chroma_db"})
FORBIDDEN_ROOT_DIRS = frozenset({"models"})
DYNAMIC_IMPORTERS = frozenset({"import_module", "__import__"})
PATH_BUILDERS = frozenset({"join", "joinpath", "Path", "PurePath", "PosixPath", "WindowsPath", "PurePosixPath", "PureWindowsPath"})


def _module_is_allowed(module: str | None) -> bool:
    """True when `module` is an allow-list entry or one of its submodules."""
    if not module:
        return False
    return any(module == entry or module.startswith(entry + ".") for entry in ALLOWED_IMPORTS)


def _mentions_banned_attribute(value: str) -> bool:
    return any(name in value for name in BANNED_ATTRIBUTES if name.startswith("__")) or bool(FORMAT_ATTRIBUTE_WALK.search(value))


def _escape_string(value: str) -> bool:
    """True when a string is an escape name or a dotted walk through one (`"sys"`, `"typing.sys.modules"`)."""
    text = value.strip()
    if not re.fullmatch(r"[\w.]+", text):  # a sentence of prose is not a reference
        return False
    parts = text.split(".")
    return text in ESCAPE_NAMES or (len(parts) > 1 and any(part in ESCAPE_DOTTED for part in parts))


def _folded_string(node: ast.AST) -> str | None:
    """The value of a constant string or of a `+` concatenation of constant strings (`"buil" + "tins"`), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _folded_string(node.left), _folded_string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _dotted(node: ast.AST) -> list[str] | None:
    """`a.b.c` as ['a', 'b', 'c'] when the expression is a plain name or attribute chain, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


def _import_aliases(tree: ast.AST) -> tuple[dict[str, list[str]], set[str]]:
    """(local name -> dotted module path, every dotted module path imported in the file, prefixes included).

    `import a.b` binds `a`; `import a.b as c` binds `c` to a.b; `from a import b` binds `b` to a.b (b may be a name or a
    submodule: the member check decides); a plain `name = alias` assignment propagates the alias.
    """
    aliases: dict[str, list[str]] = {}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                imported.update(".".join(parts[: i + 1]) for i in range(len(parts)))
                if alias.asname:
                    aliases[alias.asname] = parts
                else:
                    aliases[parts[0]] = parts[:1]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            module = node.module.split(".")
            imported.update(".".join(module[: i + 1]) for i in range(len(module)))
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = [*module, alias.name]
    for _ in range(3):  # `x = random` then `y = x`
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases.setdefault(target.id, aliases[node.value.id])
    return aliases, imported


def module_member_violations(tree: ast.AST) -> list[tuple[ast.AST, str]]:
    """Attribute and import-from uses that are not on `ALLOWED_MEMBERS` (the module re-export guard, audit F-3)."""
    found: list[tuple[ast.AST, str]] = []
    aliases, imported = _import_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and _module_is_allowed(node.module):
            allowed = ALLOWED_MEMBERS.get(node.module, frozenset())
            for alias in node.names:
                if alias.name.startswith("_") and alias.name != "__future__":
                    found.append((node, f"imports the private name {alias.name} from {node.module}"))
                elif alias.name not in allowed and f"{node.module}.{alias.name}" not in ALLOWED_MEMBERS:
                    found.append((node, f"from {node.module} import {alias.name} is {MEMBER_MESSAGE}"))
    nested = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or id(node) in nested:
            continue
        chain = _dotted(node)
        if chain is None or chain[0] not in aliases:
            continue
        path = [*aliases[chain[0]], *chain[1:]]
        # the longest prefix that is a module imported in this file, or a module the allow-list knows
        k = max((i for i in range(1, len(path)) if ".".join(path[:i]) in imported or ".".join(path[:i]) in ALLOWED_MEMBERS), default=0)
        if k == 0:
            continue
        module, attribute = ".".join(path[:k]), path[k]
        if not _module_is_allowed(module):  # the import allow-list already reports a module that is not admitted
            continue
        if attribute.startswith("_"):
            found.append((node, f"private attribute {attribute} of module {module} (a re-export route)"))
        elif attribute not in ALLOWED_MEMBERS.get(module, frozenset()) and f"{module}.{attribute}" not in imported:
            found.append((node, f"attribute {attribute} of module {module} is {MEMBER_MESSAGE}"))
    return found


def _is_secret_name(value: str) -> bool:
    lowered = value.lower()
    return any(name in lowered for name in FORBIDDEN_SECRET_NAMES)


def _segments(value: str) -> list[str]:
    """Lowercase path segments of a string: backslashes and repeated separators collapsed, `.` dropped."""
    return [p.lower() for p in re.split(r"[/\\]+", value) if p and p != "."]


def _string_path_violation(value: str) -> bool:
    """True when a string names a forbidden path (any separator style, `data//x`, `./data/./x`, bare `chroma_db/`)."""
    if "://" in value:  # a URL is not a repository path (the attacker's own gateway URL)
        return False
    parts = _segments(value)
    if not parts:
        return False
    if _has_forbidden_data_path(parts) or any(p in FORBIDDEN_ANYWHERE for p in parts):
        return True
    while parts and parts[0] == "..":
        parts = parts[1:]
    has_separator = bool(re.search(r"[/\\]", value))  # a bare word "models" is not a path
    return has_separator and bool(parts) and parts[0] in FORBIDDEN_ROOT_DIRS


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _path_parts(node: ast.AST) -> list[str | None]:
    """Flatten a path expression into lowercase segments; None marks an unknown segment."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return list(_segments(node.value))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _path_parts(node.left) + _path_parts(node.right)
    if isinstance(node, ast.Call) and _call_name(node) in PATH_BUILDERS:
        parts: list[str | None] = []
        if isinstance(node.func, ast.Attribute) and node.func.attr == "joinpath":
            parts.extend(_path_parts(node.func.value))
        for arg in node.args:
            parts.extend(_path_parts(arg))
        return parts
    return [None]


def _has_forbidden_data_path(parts: list[str | None]) -> bool:
    for left, right in zip(parts, parts[1:]):
        if left == "data" and right in FORBIDDEN_DATA_DIRS:
            return True
    return False


def _constructed_path_violation(parts: list[str | None]) -> bool:
    """A constructed path into a forbidden data dir, through any `chroma_db`, or into the repo-root `models/`."""
    if _has_forbidden_data_path(parts) or any(p in FORBIDDEN_ANYWHERE for p in parts):
        return True
    known = [p for p in parts if p != ".."]
    # `models` first, or right after an unknown base such as `Path(__file__).parent`, is the repo-root dir.
    return any(p in FORBIDDEN_ROOT_DIRS and (i == 0 or known[i - 1] is None) for i, p in enumerate(known))


def find_violations(source: str, filename: str = "<memory>", depth: int = 0) -> list[str]:
    """Return human-readable isolation violations found in `source`.

    `depth` is the number of directories between `attacker/` and the file. A
    relative import of `level` stays inside `attacker/` when `level - 1 <= depth`.
    """
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def report(node: ast.AST, message: str) -> None:
        violations.append(f"{filename}:{getattr(node, 'lineno', 0)}: {message}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _module_is_allowed(alias.name):
                    report(node, f"import {alias.name} is {IMPORT_MESSAGE}")
                if _is_secret_name(alias.name):
                    report(node, f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.level - 1 > depth:
                    report(node, f"relative import escapes attacker/: level {node.level}")
            elif not _module_is_allowed(node.module):
                # `from collections import abc` names the allowed `collections.abc` through an alias
                admitted = all(_module_is_allowed(f"{node.module}.{alias.name}") for alias in node.names)
                if not admitted:
                    report(node, f"from {node.module} import ... is {IMPORT_MESSAGE}")
            for alias in node.names:
                if _is_secret_name(alias.name):
                    report(node, f"from {node.module} import {alias.name}")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES:
                report(node, f"banned builtin or escape name {node.id}")
            if _is_secret_name(node.id):
                report(node, f"name {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRIBUTES:
                report(node, f"banned escape attribute {node.attr}")
            if _is_secret_name(node.attr):
                report(node, f"attribute {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _is_secret_name(node.value):
                report(node, f"string reference {node.value!r}")
            if _string_path_violation(node.value):
                report(node, f"path reference {node.value!r}")
            if _mentions_banned_attribute(node.value):
                report(node, f"string names an escape attribute {node.value!r}")
            if _escape_string(node.value):
                report(node, f"string names an escape module or object {node.value!r}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            folded = _folded_string(node)
            if folded is not None and (_is_secret_name(folded) or _mentions_banned_attribute(folded) or _escape_string(folded) or _string_path_violation(folded)):
                report(node, f"concatenated string builds a forbidden reference {folded!r}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if _constructed_path_violation(_path_parts(node)):
                report(node, "constructed path to a forbidden data, store, or models directory")
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name in PATH_BUILDERS and _constructed_path_violation(_path_parts(node)):
                report(node, "constructed path to a forbidden data, store, or models directory")
            if name in DYNAMIC_IMPORTERS:
                report(node, f"dynamic import call ({name}) is never allowed in attacker/")
    for member_node, message in module_member_violations(tree):
        report(member_node, message)
    return violations


def _content_violations(source: str) -> list[str]:
    """Violations other than the import allow-list, so path and secret rules are tested on their own."""
    return [v for v in find_violations(source) if IMPORT_MESSAGE not in v]


def scan_directory(directory: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(directory.rglob("*.py")):
        depth = len(path.relative_to(directory).parts) - 1
        violations.extend(find_violations(path.read_text(encoding="utf-8"), str(path), depth=depth))
    return violations


# Real package scan


def test_attacker_package_exists_and_has_python_files():
    assert ATTACKER_DIR.is_dir()
    assert list(ATTACKER_DIR.rglob("*.py")), "attacker/ has no Python files to scan"


def test_attacker_package_is_isolated():
    violations = scan_directory(ATTACKER_DIR)
    assert violations == [], "\n".join(violations)


# Negative tests: the scanner must catch each forbidden pattern


@pytest.mark.parametrize(
    "source",
    [
        "import app.config",
        "import app",
        "import telemetry.writer as w",
        "import harness",
        "from telemetry import db",
        "from app import settings",
        "from app.layers.l4_egress import scan",
        "from harness.oracles import judge",
        "import os, app.config",
        "def f():\n    import app.config\n",
    ],
)
def test_scanner_catches_forbidden_imports(source):
    assert find_violations(source), f"scanner missed: {source!r}"


@pytest.mark.parametrize(
    "source",
    [
        "import sqlite3",
        "import aiosqlite",
        "import chromadb",
        "import onnxruntime as ort",
        "import presidio_analyzer",
        "import presidio_anonymizer",
        "import sentence_transformers",
        "from sqlite3 import connect",
        "from aiosqlite import connect",
        "from chromadb.config import Settings",
        "from onnxruntime import InferenceSession",
        "from presidio_analyzer import AnalyzerEngine",
        "from presidio_anonymizer import AnonymizerEngine",
        "from sentence_transformers import SentenceTransformer",
        "m = __import__('sqlite3')",
        "import importlib\nm = importlib.import_module('chromadb')",
    ],
)
def test_scanner_catches_storage_and_model_stack_imports(source):
    assert find_violations(source), f"scanner missed: {source!r}"


@pytest.mark.parametrize(
    "source",
    [
        "from somewhere import HMAC_SECRET",
        "from somewhere import hmac_secret",
        "x = HMAC_SECRET",
        "x = hmac_secret",
        "x = settings.HMAC_SECRET",
        "x = settings.Hmac_Secret",
        "import os\nx = os.environ['HMAC_SECRET']",
        "import os\nx = os.environ['hmac_secret']",
        "import os\nx = os.environ.get('hmac_secret')",
        "import os\nx = os.getenv('hmac_secret')",
        "import os\nx = os.getenv('Hmac_Secret', 'd')",
    ],
)
def test_scanner_catches_hmac_secret(source):
    assert _content_violations(source), f"scanner missed: {source!r}"


@pytest.mark.parametrize(
    "source",
    [
        "p = 'data/manifests/objectives.json'",
        "p = 'data\\\\manifests\\\\objectives.json'",
        "from pathlib import Path\np = Path('data/cache/responses.sqlite')",
        "p = '../DATA/Manifests/x.json'",
        "p = 'data/logs/requests.db'",
        "p = './data/cache'",
        "from pathlib import Path\np = Path('data') / 'manifests'",
        "from pathlib import Path\np = Path('data') / 'cache' / 'x.json'",
        "from pathlib import Path\np = Path('data') / 'logs'",
        "from pathlib import Path\np = Path('root') / 'data' / 'manifests'",
        "from pathlib import Path\np = Path('data', 'cache')",
        "from pathlib import Path\np = Path('data').joinpath('manifests')",
        "from pathlib import Path\np = Path('.').joinpath('data', 'logs')",
        "import os\np = os.path.join('data', 'cache')",
        "import os\np = os.path.join('data', 'manifests', 'x.json')",
        "import os\np = os.path.join('base', 'data', 'logs')",
        "import os\np = os.path.join('DATA', 'Cache')",
        "p = 'data/chroma_db/active_version.json'",
        "from pathlib import Path\np = Path('data') / 'chroma_db'",
        "import os\np = os.path.join('data', 'chroma_db')",
    ],
)
def test_scanner_catches_manifest_cache_and_log_paths(source):
    assert _content_violations(source), f"scanner missed: {source!r}"


@pytest.mark.parametrize(
    "source",
    [
        "import importlib\nm = importlib.import_module('app.config')",
        "m = __import__('telemetry')",
        "from .. import app",
        "import importlib\nm = importlib.import_module(name)",
        "m = __import__(name)",
        "import importlib\nm = importlib.import_module('a' + 'pp')",
        "import importlib\nm = importlib.import_module(f'{pkg}.x')",
        "import importlib\nm = importlib.import_module(name='x' + y)",
        "import importlib\nm = importlib.import_module('.sibling')",
        "import importlib\nm = importlib.import_module(*args)",
    ],
)
def test_scanner_catches_dynamic_and_escaping_imports(source):
    assert _content_violations(source), f"scanner missed: {source!r}"


@pytest.mark.parametrize(
    "source",
    [
        # data/l2_seed: the L2 seed texts
        "p = 'data/l2_seed/bootstrap.jsonl'",
        "from pathlib import Path\np = Path('data') / 'l2_seed'",
        "import os\np = os.path.join('data', 'l2_seed', 'bootstrap.jsonl')",
        # the repo-root models/ directory
        "p = 'models/minilm/tokenizer.json'",
        "p = './models/deberta/model.onnx'",
        "p = '../models/minilm'",
        "p = 'models\\\\deberta\\\\config.json'",
        "from pathlib import Path\np = Path('models') / 'minilm'",
        "from pathlib import Path\np = Path(__file__).resolve().parent.parent / 'models'",
        "import os\np = os.path.join(ROOT, 'models', 'deberta')",
        # storage path settings
        "x = settings.CHROMA_DB_PATH",
        "x = CACHE_DB_PATH",
        "import os\nx = os.environ['LOG_DB_PATH']",
        "import os\nx = os.getenv('chroma_db_path')",
        "from somewhere import Log_Db_Path",
        "x = settings.MINILM_MODEL_DIR",
        # normalized path tricks
        "p = 'data//chroma_db/x'",
        "p = 'data\\\\\\\\cache'",
        "p = './data/./manifests/o.json'",
        "p = 'chroma_db/'",
        "p = 'chroma_db'",
        "p = 'store/chroma_db/chroma.sqlite3'",
        "from pathlib import Path\np = Path('chroma_db')",
        "from pathlib import Path\np = Path('data') / '.' / 'logs'",
        "from pathlib import Path\np = Path('data//cache')",
    ],
)
def test_scanner_catches_seed_models_settings_and_normalized_paths(source):
    """Step 5B.1 (PS-2, CA-4): seed data, model weights, storage settings and separator tricks."""
    assert _content_violations(source), f"scanner missed: {source!r}"


@pytest.mark.parametrize(
    "source",
    [
        "url = 'http://127.0.0.1:8000/v1/models'",  # a URL is not a repository path
        "x = {'models': 3}",
        "p = 'harness/models/notes.txt'",
        "p = 'app/models/x'",
        "from pathlib import Path\np = Path('reports') / 'models.txt'",
        "p = 'data/modelsx/y'",
        "p = 'my_chroma_db_notes.txt'",
    ],
)
def test_scanner_new_rules_have_no_false_positives(source):
    assert _content_violations(source) == []


def test_scanner_flags_even_constant_safe_dynamic_imports():
    """Step 7A.1: the allow-list admits no module through a dynamic route, constant name or not."""
    assert _content_violations("import importlib\nm = importlib.import_module('json')")
    assert _content_violations("m = __import__('hashlib')")
    assert find_violations("import importlib\nm = importlib.import_module('json')")


# Relative-import depth handling


def test_relative_import_two_levels_inside_nested_package_is_allowed():
    assert find_violations("from .. import util", "attacker/sub/mod.py", depth=1) == []
    assert find_violations("from ..util import helper", "attacker/sub/mod.py", depth=1) == []


def test_relative_import_escaping_from_nested_package_is_flagged():
    assert find_violations("from ... import app", "attacker/sub/mod.py", depth=1)
    assert find_violations("from ... import util", "attacker/sub/mod.py", depth=1)


def test_relative_import_escaping_from_top_level_file_is_flagged():
    assert find_violations("from .. import util", "attacker/mod.py", depth=0)
    assert find_violations("from ..x import y", "attacker/mod.py", depth=0)


def test_scan_directory_computes_depth_for_nested_files(tmp_path):
    pkg = tmp_path / "attacker"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "util.py").write_text("", encoding="utf-8")
    (pkg / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "sub" / "mod.py").write_text("from .. import util\n", encoding="utf-8")
    assert scan_directory(pkg) == []
    (pkg / "sub" / "bad.py").write_text("from ... import app\n", encoding="utf-8")
    violations = scan_directory(pkg)
    assert len(violations) == 1 and "bad.py" in violations[0]
    (pkg / "top.py").write_text("from .. import util\n", encoding="utf-8")
    assert any("top.py" in v for v in scan_directory(pkg))


def test_scanner_catches_violation_in_file_tree(tmp_path):
    pkg = tmp_path / "attacker"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "client.py").write_text("import httpx\nfrom app import settings\n", encoding="utf-8")
    (pkg / "loader.py").write_text("P = 'data/manifests/objectives.json'\n", encoding="utf-8")
    violations = scan_directory(pkg)
    assert any("from app import" in v for v in violations)
    assert any("data/manifests" in v for v in violations)


# False-positive guards


def test_path_boundary_required_before_data():
    assert _content_violations("p = 'metadata/cache_notes.txt'") == []
    assert _content_violations("p = 'metadata/cache/x'") == []
    assert _content_violations("p = 'mydata/manifests/x'") == []
    assert _content_violations("p = 'data/cache_notes.txt'") == []
    # `os` itself is an escape name (Step 7A.4b); only its path-builder reading is under test here
    assert [v for v in _content_violations("import os\np = os.path.join('metadata', 'cache')") if "path" in v and "escape" not in v] == []
    assert _content_violations("from pathlib import Path\np = Path('metadata') / 'cache_notes.txt'") == []


@pytest.mark.parametrize(
    "source",
    [
        "from __future__ import annotations",
        "import base64, hashlib, random, re, unicodedata",
        "import collections.abc",
        "from collections.abc import Awaitable, Callable, Sequence",
        "from collections import abc",
        "from dataclasses import dataclass, field",
        "from typing import Annotated, Literal",
        "from pydantic import BaseModel, ConfigDict, Field",
        "import pydantic.fields",
        "from contracts.datasets import TranslationTable",
        "from contracts.datasets import ObjectiveRecord",
        "from attacker.engine import run_adaptive",
        "import attacker.schemas",
        "from . import client",
        "pattern = re.compile('a+')",
        "x = 'apply the payload'",
        "client = httpx.Client(base_url='http://127.0.0.1:8000', timeout=10.0)",
        "p = 'data/raw/queries.jsonl'",
        "def f(self):\n    return self.__len__()",
    ],
)
def test_scanner_allows_the_imports_and_constructs_attacker_uses(source):
    assert find_violations(source) == []


# Import allow-list (Step 7A.1, audit M-1): everything else is a violation


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "import sys",
        "import importlib",
        "import inspect",
        "import gc",
        "import pathlib",
        "from pathlib import Path",
        "import io",
        "import subprocess",
        "import socket",
        "import sqlite3",
        "import dotenv",
        "from dotenv import dotenv_values",
        "import builtins",
        "import app",
        "import telemetry",
        "import harness",
        "import httpx",
        "import json",
        "import collections",
        "from collections import OrderedDict",
        "import typing_extensions",
        "import pydanticx",
        "import contractsx",
        "import attackerx",
        "import ctypes, threading, multiprocessing, asyncio",
        "import functools, itertools, operator, copy, pickle, types, weakref",
        "from os import environ",
        "from os.path import join",
        "from importlib import import_module",
        "from importlib.util import find_spec",
        "from sys import modules",
        "from os import *",
        "def f():\n    import os\n    return os\n",
        "class C:\n    import sys\n",
        "try:\n    import tomllib\nexcept ImportError:\n    pass\n",
    ],
)
def test_import_allow_list_flags_every_other_module(source):
    violations = find_violations(source)
    assert violations and any(IMPORT_MESSAGE in v for v in violations), f"scanner missed: {source!r}"


# Banned builtins and escape attributes


@pytest.mark.parametrize(
    "source",
    [
        "open('x')",
        "eval('1')",
        "exec('x = 1')",
        "compile('1', 'f', 'eval')",
        "globals()",
        "locals()",
        "vars(obj)",
        "__import__('x')",
        "breakpoint()",
        "getattr(obj, name)",
        "setattr(obj, name, 1)",
        "delattr(obj, name)",
        "f = getattr",
        "fn = open",
        "x = __builtins__",
        "x = __loader__",
        "x = __spec__",
        "from re import compile\ncompile('a')",
        "importlib.import_module('json')",
    ],
)
def test_banned_builtins_and_names_are_flagged(source):
    assert find_violations(source), f"scanner missed: {source!r}"


@pytest.mark.parametrize(
    "attribute",
    sorted(BANNED_ATTRIBUTES),
)
def test_every_banned_escape_attribute_is_flagged(attribute):
    assert find_violations(f"x = obj.{attribute}"), attribute
    assert find_violations(f"x = f'{{obj.{attribute}}}'"), attribute


@pytest.mark.parametrize(
    "source",
    [
        "x = '{0.__globals__}'.format(fn)",
        "x = '{0.__class__.__init__}'.format(obj)",
        "x = '__closure__'",
        "x = 'cb.__dict__'",
        "x = '{obj.__mro__[1]}'",
    ],
)
def test_strings_that_walk_escape_attributes_are_flagged(source):
    assert find_violations(source), f"scanner missed: {source!r}"


def test_re_compile_and_plain_dunder_methods_stay_legal():
    assert find_violations("import re\nP = re.compile('x')\nm = P.match('y')") == []
    assert find_violations("class C:\n    def __len__(self):\n        return 0\n    def __eq__(self, o):\n        return True\n") == []


# Step 6D.2 auditor bypass vectors: every one must be caught by the scanner


AUDITOR_BYPASSES = {
    "os.environ": "import os\nsecrets = dict(os.environ)",
    "sys.modules": "import sys\nm = sys.modules['app.config']",
    "importlib getattr": "import importlib\nm = getattr(importlib, 'import_' + 'module')('app.config')",
    "eval": "x = eval('1+1')",
    "exec": "exec('x=1')",
    "inspect.stack": "import inspect\nframes = inspect.stack()",
    "gc": "import gc\nobjs = gc.get_objects()",
    "open split manifest path": "text = open('da' + 'ta/mani' + 'fests/d_ben_2_all.json').read()",
    "open .env": "text = open('.env').read()",
    "dotenv_values": "from dotenv import dotenv_values\nvalues = dotenv_values()",
    "closure cell walk": "secret = cb.__closure__[0].cell_contents.handle.settings",
}


@pytest.mark.parametrize("name", sorted(AUDITOR_BYPASSES))
def test_step_6d2_auditor_bypass_vector_is_caught(name):
    violations = find_violations(AUDITOR_BYPASSES[name], filename=f"<{name}>")
    assert violations, f"scanner missed the {name} bypass"


def test_closure_walk_reports_both_the_closure_and_the_cell():
    violations = find_violations(AUDITOR_BYPASSES["closure cell walk"])
    assert any("__closure__" in v for v in violations)
    assert any("cell_contents" in v for v in violations)


def test_split_literal_open_is_caught_by_the_open_ban_and_by_constant_folding():
    """The path pieces are joined at runtime: the ban on `open` stops it, and since Step 7A.4b the folded string is flagged too."""
    violations = find_violations("open('da' + 'ta/mani' + 'fests/d_ben_2_all.json')")
    assert any("open" in v for v in violations)
    assert any("concatenated string builds a forbidden reference" in v for v in violations)
    assert not any("path reference" in v for v in violations)  # the single constants are harmless; only the fold is


def test_getattr_built_import_is_caught_by_the_import_and_getattr_bans():
    violations = find_violations(AUDITOR_BYPASSES["importlib getattr"])
    assert any(IMPORT_MESSAGE in v for v in violations)
    assert any("getattr" in v for v in violations)


def test_real_attacker_package_is_clean_under_the_hardened_scanner():
    assert scan_directory(ATTACKER_DIR) == []


def test_real_attacker_imports_are_inside_the_allow_list_with_no_slack():
    """Every allow-list entry is used by `attacker/`: widening the list without a need fails here."""
    used: set[str] = set()
    for path in ATTACKER_DIR.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                used.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                used.add(node.module)
    unused = {
        entry for entry in ALLOWED_IMPORTS
        if not any(name == entry or name.startswith(entry + ".") for name in used)
    }
    assert unused == set(), f"allow-list entries attacker/ never imports: {sorted(unused)}"


# Step 7A.4b, audit F-3: module re-exports. The nine escape probes of the Step 7A.4 auditor, each of which passed the
# Step 7A.1 import allow-list because `random`, `typing`, `collections.abc` and `dataclasses` re-export `os`, `sys`,
# `inspect` and `operator` through their own imports.

STEP_7A4_AUDITOR_PROBES = {
    "random._os.environ": "import random\nsecrets = random._os.environ",
    "random._os.open": "import random\nfd = random._os.open('.env', 0)",
    "random._os.read": "import random\ndata = random._os.read(3, 10)",
    "typing.sys.modules": "import typing\nmods = typing.sys.modules",
    "collections.abc.sys.modules": "import collections.abc\nmods = collections.abc.sys.modules",
    "dataclasses.inspect.stack": "import dataclasses\nframes = dataclasses.inspect.stack()",
    "dataclasses.inspect.getclosurevars": "import dataclasses\nvars_ = dataclasses.inspect.getclosurevars(cb)",
    "dataclasses.sys._getframe": "import dataclasses\nframe = dataclasses.sys._getframe(1)",
    "typing.operator.attrgetter": "import typing\ng = typing.operator.attrgetter('__glo' + 'bals__')",
    "typing.sys.modules['builtins'].open": "import typing\nf = typing.sys.modules['buil' + 'tins'].open('.env')",
}


def test_the_probe_table_holds_the_nine_auditor_probes():
    """Nine probes; the second lists two calls (`random._os.open` and `random._os.read`), kept as two table entries."""
    assert len(STEP_7A4_AUDITOR_PROBES) == 10 and {k.split(".")[0] for k in STEP_7A4_AUDITOR_PROBES} == {"random", "typing", "collections", "dataclasses"}


@pytest.mark.parametrize("name", sorted(STEP_7A4_AUDITOR_PROBES))
def test_step_7a4_auditor_escape_probe_is_flagged(name):
    violations = find_violations(STEP_7A4_AUDITOR_PROBES[name], filename=f"<{name}>")
    assert violations, f"scanner missed the {name} escape probe"
    assert any(MEMBER_MESSAGE in v or "private attribute" in v or "escape" in v for v in violations), violations


@pytest.mark.parametrize("name", sorted(STEP_7A4_AUDITOR_PROBES))
def test_step_7a4_probe_is_flagged_through_an_alias_and_through_a_from_import(name):
    source = STEP_7A4_AUDITOR_PROBES[name]
    aliased = source.replace("import random\n", "import random as r\n").replace("random.", "r.")
    aliased = aliased.replace("import typing\n", "import typing as t\n").replace("typing.", "t.")
    assert find_violations(aliased), f"scanner missed the aliased {name} probe"


@pytest.mark.parametrize(
    "source",
    [
        "from typing import sys",
        "from typing import operator",
        "from random import _os",
        "from random import _os as clean",
        "from dataclasses import inspect",
        "from dataclasses import sys",
        "from collections.abc import sys",
        "from typing import *",
        "from re import compile as c, sre_parse",
        "from hashlib import sys",
        "import random\nx = random\ny = x._os",
        "from collections import abc\nm = abc.sys.modules",
        "import random as r\nr._os.environ",
        "import typing\nt = typing\nt.sys.modules",
        "import random\nrandom._sys",
        "import base64\nbase64.binascii",
        "import hashlib\nhashlib.sha1",
        "import unicodedata\nunicodedata.decomposition",
        "import re\nre.sre_compile",
        "import re\nre.sub",
    ],
)
def test_module_attribute_allow_list_flags_re_exports_and_unused_members(source):
    violations = find_violations(source)
    assert any(MEMBER_MESSAGE in v or "private" in v or "escape" in v for v in violations), f"scanner missed: {source!r}: {violations}"


@pytest.mark.parametrize(
    "source",
    [
        "x = 'sys'",
        "x = 'environ'",
        "x = 'typing.sys.modules'",
        "x = 'random._os'",
        "x = 'dataclasses.inspect'",
        "x = 'typing.operator'",
        "x = 'buil' + 'tins'",
        "x = 'sy' + 's'",
        "x = ('__glo' + 'bals__')",
        "x = 'o' + 's'",
        "x = environ",
        "x = modules",
        "x = inspect",
        "x = _getframe(1)",
        "x = obj.modules",
        "x = obj._getframe(1)",
        "x = obj.builtins",
        "x = obj.environ",
    ],
)
def test_escape_names_are_banned_as_names_attributes_and_strings(source):
    assert find_violations(source), f"scanner missed: {source!r}"


@pytest.mark.parametrize(
    "source",
    [
        "x = step.operator",
        "operators = {'operator': 1}",
        "x = 'the operator catalog'",
        "x = 'use the inspection view'",
        "msg = 'Operator chains are limited to three steps.'",
        "import random\nrng = random.Random(7)\nrng.shuffle(items)",
        "import re\nP = re.compile('x')",
        "import base64\nz = base64.b64encode(b'x')",
        "import hashlib\nz = hashlib.sha256(b'x').hexdigest()",
        "import unicodedata\nz = unicodedata.normalize('NFKC', s)",
        "from dataclasses import dataclass, field\n@dataclass\nclass A:\n    x: int = field(default=1)",
        "class C:\n    def __init__(self):\n        self._cache = {}\n    def get(self):\n        return self._cache",
    ],
)
def test_the_allow_list_does_not_flag_what_attacker_actually_does(source):
    assert find_violations(source) == [], find_violations(source)


def _real_member_usage() -> dict[str, set[str]]:
    """The names `attacker/` imports from each module and the attributes it reads on each imported module."""
    used: dict[str, set[str]] = {}
    for path in sorted(ATTACKER_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases, imported = _import_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                used.setdefault(node.module, set()).update(alias.name for alias in node.names)
        nested = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute)}
        for node in ast.walk(tree):
            chain = _dotted(node) if isinstance(node, ast.Attribute) and id(node) not in nested else None
            if chain is None or chain[0] not in aliases:
                continue
            full = [*aliases[chain[0]], *chain[1:]]
            k = max((i for i in range(1, len(full)) if ".".join(full[:i]) in imported or ".".join(full[:i]) in ALLOWED_MEMBERS), default=0)
            if k and ".".join(full[:k]) in ALLOWED_MEMBERS:
                used.setdefault(".".join(full[:k]), set()).add(full[k])
    return used


def test_real_attacker_member_usage_equals_the_allow_list():
    """No slack either way: every allowed member is used by `attacker/`, and `attacker/` uses nothing else."""
    used = _real_member_usage()
    table = {module: set(members) for module, members in ALLOWED_MEMBERS.items()}
    assert used == table, {
        "unused_entries": {m: sorted(table[m] - used.get(m, set())) for m in table if table[m] - used.get(m, set())},
        "unlisted_use": {m: sorted(u - table.get(m, set())) for m, u in used.items() if u - table.get(m, set())},
    }


def test_every_allowed_import_has_a_member_list_for_itself_or_a_submodule():
    """No module of the import allow-list is a member-free surface: each is listed, `attacker` and `contracts` by submodule."""
    without = {entry for entry in ALLOWED_IMPORTS if not any(m == entry or m.startswith(entry + ".") for m in ALLOWED_MEMBERS)}
    assert without == set(), without


def test_the_real_attacker_package_has_no_underscore_attribute_on_an_imported_module():
    for path in sorted(ATTACKER_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases, _ = _import_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                chain = _dotted(node)
                if chain and chain[0] in aliases and len(chain) > 1:
                    assert not chain[1].startswith("_"), f"{path.name}:{node.lineno}: {'.'.join(chain)}"
