"""Runtime environment resolution with zero hardcoded host-specific paths.

Every path is configured explicitly via CLI arguments or `DOJO_BENCH_*`
environment variables (or falls back to clean standard defaults).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PACKAGE_DIR / "manifests" / "roboatomic_718.json"


@dataclass(frozen=True)
class RuntimeConfig:
    """Paths required only when executing closed-loop simulations (`dojo-bench run`).

    Offline commands (`list`, `validate`, `score`) need none of these paths.
    """
    robodojo_python: Path
    robodojo_root: Path
    schedules_dir: Path
    repo_root: Path = PACKAGE_DIR.parent
    extra_pythonpath: tuple[Path, ...] = ()

    @classmethod
    def from_env_and_args(cls, args=None) -> "RuntimeConfig":
        def pick(attr: str, env_key: str, default: str) -> Path:
            val = getattr(args, attr, None) if args is not None else None
            if val:
                return Path(val).expanduser()
            env_val = os.environ.get(env_key)
            if env_val:
                return Path(env_val).expanduser()
            return Path(default)

        extra_raw = os.environ.get("DOJO_BENCH_EXTRA_PYTHONPATH", "")
        extra = tuple(Path(p) for p in extra_raw.split(os.pathsep) if p.strip())

        return cls(
            robodojo_python=pick("robodojo_python", "DOJO_BENCH_ROBODOJO_PY", sys.executable),
            robodojo_root=pick("robodojo_root", "DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo"),
            schedules_dir=pick("schedules_dir", "DOJO_BENCH_SCHEDULES_DIR", "./bench_assets"),
            repo_root=pick("repo_root", "DOJO_BENCH_REPO_ROOT", str(PACKAGE_DIR.parent)),
            extra_pythonpath=extra,
        )

    def resolve_schedule(self, rel_path: str) -> Path:
        p = Path(rel_path)
        if p.is_absolute():
            return p
        direct = self.schedules_dir / p
        if direct.exists():
            return direct
        nested = self.schedules_dir / "schedules" / p
        if nested.exists():
            return nested
        return direct
