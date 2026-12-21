"""Self-contained RoboAtomic 718-setting manifest loader and validator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dojo_bench import BENCH_VERSION
from dojo_bench.config import DEFAULT_MANIFEST

SUITES = ("verb_switch", "contact_primitives", "spatial", "long_dual", "visual_stress")

SUITE_GROUPS = {
    "all": SUITES,
    "core": ("verb_switch", "contact_primitives"),
    "verb_switch": ("verb_switch",),
    "contact_primitives": ("contact_primitives",),
    "spatial": ("spatial",),
    "long_dual": ("long_dual",),
    "visual_stress": ("visual_stress",),
}

EXPECTED_COUNTS = {
    "verb_switch": 140,
    "contact_primitives": 80,
    "spatial": 240,
    "long_dual": 150,
    "visual_stress": 108,
}


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_MANIFEST
    return json.loads(p.read_text(encoding="utf-8"))


def validate_manifest(data: dict[str, Any]) -> list[str]:
    """Return a list of validation errors (empty list means valid RoboAtomic manifest)."""
    errors: list[str] = []
    ver = data.get("version")
    if ver != BENCH_VERSION:
        errors.append(f"unexpected manifest version: {ver!r}, expected {BENCH_VERSION!r}")
        return errors

    suites = data.get("suites")
    if not isinstance(suites, dict):
        return ["missing 'suites' mapping"]

    total = 0
    for name, expected_n in EXPECTED_COUNTS.items():
        rows = suites.get(name)
        if not isinstance(rows, list):
            errors.append(f"suite {name!r} missing or not a list")
            continue
        if len(rows) != expected_n:
            errors.append(f"suite {name!r} has {len(rows)} cases, expected {expected_n}")
        keys = [r.get("key") for r in rows]
        if len(set(keys)) != len(keys) or any(not k for k in keys):
            errors.append(f"suite {name!r} has duplicate or empty keys")
        for r in rows:
            for v in r.values():
                if isinstance(v, str) and ("/experiment/" in v or "D:\\" in v or "/home/" in v):
                    errors.append(f"hardcoded host path found in {name}/{r.get('key')}: {v}")
        total += len(rows)

    if total != 718:
        errors.append(f"total cases={total}, expected 718")
    return errors


def iter_cases(
    manifest: dict[str, Any],
    suite: str = "all",
    substr: str | None = None,
) -> list[dict[str, Any]]:
    """Return ordered manifest cases matching suite group and optional substring filter."""
    selected = SUITE_GROUPS[suite]
    out: list[dict[str, Any]] = []
    suites_dict = manifest.get("suites") or {}
    for sname in selected:
        if sname not in suites_dict:
            continue
        for row in suites_dict[sname]:
            if substr and substr not in row["key"] and substr not in str(row.get("task", "")):
                continue
            out.append(dict(row, suite=sname))
    return out
