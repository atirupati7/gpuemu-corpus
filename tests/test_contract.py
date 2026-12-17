"""docs/CONTRACT.md documents every driver flag, meta.json field and env var the code reads."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = (ROOT / "docs" / "CONTRACT.md").read_text()
CODE_DIRS = ("drivers", "analysis", "scripts", "gpuemu_corpus")


def _py_files():
    for d in CODE_DIRS:
        yield from (ROOT / d).glob("*.py")


def test_every_driver_flag_is_documented():
    flags = set()
    for path in (ROOT / "drivers").glob("*.py"):
        flags |= set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', path.read_text()))
    assert flags, "no driver flags found"
    missing = sorted(f for f in flags if f"`{f}`" not in CONTRACT)
    assert not missing, f"driver flags missing from docs/CONTRACT.md: {missing}"


def test_every_meta_field_is_documented():
    keys = set()
    for meta in (ROOT / "gpuemu_corpus" / "data").glob("*/meta.json"):
        keys |= set(json.loads(meta.read_text()))
    missing = sorted(k for k in keys if f"| `{k}` |" not in CONTRACT)
    assert not missing, f"meta.json fields missing from docs/CONTRACT.md: {missing}"


def test_every_env_var_read_is_documented():
    names = set()
    for path in _py_files():
        names |= set(re.findall(r'os\.environ(?:\.get)?\(\s*"([A-Z_]+)"', path.read_text()))
        names |= set(re.findall(r'os\.environ\[\s*"([A-Z_]+)"\s*\]', path.read_text()))
    assert names, "no environment variables found"
    missing = sorted(n for n in names if f"`{n}`" not in CONTRACT)
    assert not missing, f"env vars missing from docs/CONTRACT.md: {missing}"
