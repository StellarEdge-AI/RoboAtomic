#!/usr/bin/env python3
"""Preflight check for closed-loop RoboAtomic evaluation on Isaac Sim + RoboDojo.

Verifies:
  1. RoboAtomic package & self-contained `dojo_bench.sim_runtime` imports
  2. Required simulation Python dependencies (numpy, scipy, PIL, websockets, omegaconf, transforms3d)
  3. Official RoboDojo root layout (ARX-X5 URDF, env_cfg, task configs, USD assets)
  4. CUDA GPU availability & Isaac Sim / Isaac Lab Python modules (when running inside sim Python)
  5. System FFmpeg with libx264 encoder & Vulkan availability
"""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _check(name: str, ok: bool, detail: str) -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify RoboAtomic closed-loop simulation environment")
    ap.add_argument(
        "--robodojo-root",
        type=Path,
        default=Path(os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")),
        help="Path to the official RoboDojo repository root",
    )
    ap.add_argument(
        "--cpu-only",
        action="store_true",
        help="Only check CPU-safe RoboAtomic runtime imports (skip Isaac Sim / CUDA / RoboDojo checks)",
    )
    args = ap.parse_args(argv)

    all_ok = True

    # 1. Self-contained RoboAtomic runtime modules
    for mod in (
        "dojo_bench",
        "dojo_bench.sim_runtime.ws_client",
        "dojo_bench.sim_runtime.ee_chunk",
        "dojo_bench.sim_runtime.embodiments",
        "dojo_bench.sim_runtime.urdf_model",
        "dojo_bench.sim_runtime.native_env",
        "dojo_bench.sim_runtime.scene_truth",
        "dojo_bench.sim_runtime.robodojo_adapter",
        "dojo_bench.sim_runtime.core_worker",
    ):
        try:
            importlib.import_module(mod)
            all_ok &= _check(f"import {mod}", True, "ok")
        except Exception as exc:
            all_ok &= _check(f"import {mod}", False, repr(exc))

    # 2. Python simulation packages
    for mod in ("numpy", "scipy", "PIL", "msgpack", "websockets", "omegaconf", "yaml", "transforms3d"):
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "installed")
            all_ok &= _check(f"pkg {mod}", True, str(ver))
        except Exception as exc:
            all_ok &= _check(f"pkg {mod}", False, f"missing ({exc})")

    if args.cpu_only:
        return 0 if all_ok else 1

    # 3. Official RoboDojo checkout & ARX-X5 assets
    rd = args.robodojo_root.expanduser().resolve()
    all_ok &= _check("robodojo_root", rd.is_dir(), str(rd))
    if rd.is_dir():
        expected = [
            "env_cfg/arx_x5.yml",
            "Assets/Robots/x5/X5A.urdf",
            "Assets/Robots/x5/robot_config.yml",
            "task/RoboDojo/config/stack_bowls.yml",
            "Assets/Object/RoboDojo",
        ]
        for rel in expected:
            p = rd / rel
            all_ok &= _check(f"asset {rel}", p.exists(), str(p))

    # 4. CUDA & Isaac Sim
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        gpu_info = f"{torch.cuda.device_count()} GPU(s)" if cuda_ok else "CUDA unavailable"
        all_ok &= _check("torch.cuda", cuda_ok, gpu_info)
    except Exception as exc:
        all_ok &= _check("torch.cuda", False, repr(exc))

    for mod in ("isaaclab", "isaacsim"):
        try:
            importlib.import_module(mod)
            all_ok &= _check(f"sim {mod}", True, "installed")
        except Exception as exc:
            all_ok &= _check(f"sim {mod}", False, f"not importable in {sys.executable} ({exc})")

    # 5. FFmpeg libx264 & Vulkan
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        enc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], text=True, capture_output=True)
        has_264 = "libx264" in (enc.stdout or "")
        all_ok &= _check("ffmpeg libx264", has_264, ffmpeg if has_264 else "libx264 encoder missing")
    else:
        all_ok &= _check("ffmpeg libx264", False, "ffmpeg not on PATH")

    vulkan = shutil.which("vulkaninfo")
    all_ok &= _check("vulkaninfo", vulkan is not None, vulkan or "install vulkan-tools")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
