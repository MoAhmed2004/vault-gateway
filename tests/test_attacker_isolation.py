"""Attacker isolation guard (PS-2, §5.2, AGENTS.md Rule 9, Step 7A.1 audit M-1).

`attacker/` may talk to the gateway only through the harness-supplied callback.
`attacker/` stays in the harness process (spec R-5), so this scan is a static
guard and not a sandbox. An AST scan of every `.py` file under `attacker/`
fails on:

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
- relative imports that climb out of `attacker/`.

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
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if _constructed_path_violation(_path_parts(node)):
                report(node, "constructed path to a forbidden data, store, or models directory")
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name in PATH_BUILDERS and _constructed_path_violation(_path_parts(node)):
                report(node, "constructed path to a forbidden data, store, or models directory")
            if name in DYNAMIC_IMPORTERS:
                report(node, f"dynamic import call ({name}) is never allowed in attacker/")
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
    assert _content_violations("import os\np = os.path.join('metadata', 'cache')") == []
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
        "from contracts import Outcome, canonical_hash",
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


def test_split_literal_open_is_caught_by_the_open_ban_not_by_path_matching():
    """The path pieces are joined at runtime, so only the ban on `open` can stop this one."""
    violations = find_violations("open('da' + 'ta/mani' + 'fests/d_ben_2_all.json')")
    assert any("open" in v for v in violations)
    assert not any("path reference" in v for v in violations)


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
