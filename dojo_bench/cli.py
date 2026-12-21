"""Unified CLI entry point (`dojo-bench`).

Subcommands:
  dojo-bench list         [--suite all|core|verb_switch|contact_primitives|spatial|long_dual|visual_stress] [--filter STR]
  dojo-bench validate     [--manifest PATH]
  dojo-bench fetch-assets --dest DIR [--source PATH_OR_URL]
  dojo-bench doctor       [--policy URL] [--schedules-dir DIR]
  dojo-bench run          --policy URL [--policy URL ...] --name MODEL --out DIR [options]
  dojo-bench score        RUN_DIR [RUN_DIR ...] [--runs-root DIR] [--mode common|independent] [--format table|markdown|json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from dojo_bench import __version__
from dojo_bench.config import RuntimeConfig
from dojo_bench.doctor import fetch_assets, run_doctor
from dojo_bench.manifest import SUITE_GROUPS, iter_cases, load_manifest, validate_manifest
from dojo_bench.policy_adapter import PROTOCOLS
from dojo_bench.runner import run_benchmark
from dojo_bench.scorer import format_table, score_run_dirs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dojo-bench",
        description="RoboAtomic: An Atomic-Level, Physics-Verified Benchmark for Generalist Bimanual Manipulation Policies (718 settings / policy)",
    )
    parser.add_argument("--version", action="version", version=f"dojo-bench {__version__}")
    subs = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = subs.add_parser("list", help="list cases in the 718-setting RoboAtomic manifest")
    p_list.add_argument("--suite", choices=tuple(SUITE_GROUPS), default="all")
    p_list.add_argument("--filter", dest="substr", help="filter by case key or task substring")
    p_list.add_argument("--manifest", type=Path, help="override manifest JSON path")
    p_list.add_argument("--json", action="store_true", help="emit JSON list")

    # validate
    p_val = subs.add_parser("validate", help="validate the 718-setting RoboAtomic manifest")
    p_val.add_argument("--manifest", type=Path, help="override manifest JSON path")

    # run
    p_run = subs.add_parser("run", help="run benchmark suites against any policy WebSocket server(s)")
    p_run.add_argument("--policy", action="append", required=True, help="policy WS URL (repeatable for multi-server load balancing)")
    p_run.add_argument("--name", required=True, help="model display/run name (arbitrary; zero code edits needed)")
    p_run.add_argument("--out", type=Path, required=True, help="output run directory")
    p_run.add_argument("--suite", choices=tuple(SUITE_GROUPS), default="all")
    p_run.add_argument("--seed", type=int, default=0, help="replication seed index (0 for primary run; 1 or 2 for D4/D5 multi-seed)")
    p_run.add_argument("--protocol", choices=PROTOCOLS, default="auto", help="policy wire protocol (default: auto-detect)")
    p_run.add_argument("--replan-steps", default="auto", help="integer chunk horizon 1..64 or 'auto'")
    p_run.add_argument("--no-unit-quat", action="store_true", help="disable automatic EE quaternion unit normalization")
    p_run.add_argument("--ckpt-tag", help="optional checkpoint tag recorded in run_meta.json")
    p_run.add_argument("--gpus", default="0", help="comma-separated GPU indices for simulation workers, e.g. 0,1,2,3")
    p_run.add_argument("--per-gpu", type=int, default=4, help="max concurrent Spatial/Long-Dual sims per GPU (Core caps at 3)")
    p_run.add_argument("--max-retries", type=int, default=2)
    p_run.add_argument("--timeout-s", type=int, default=900)
    p_run.add_argument("--filter", dest="substr", help="restrict to matching case keys or task names")
    p_run.add_argument("--manifest", type=Path, help="override manifest JSON path")
    p_run.add_argument("--dry-run", action="store_true", help="print job plan without contacting server or launching sims")
    # Runtime path overrides (all configurable via DOJO_BENCH_* env vars as well)
    p_run.add_argument("--robodojo-python", type=Path, help="Python executable inside the RoboDojo/Isaac Sim environment")
    p_run.add_argument("--robodojo-root", type=Path, help="path to the official RoboDojo repository root")
    p_run.add_argument("--schedules-dir", type=Path, help="path to extracted Track I schedules & fixtures (`dojo-bench fetch-assets`)")

    # score
    p_sc = subs.add_parser("score", help="score 1 or N canonical RoboAtomic run directories")
    p_sc.add_argument("run_dirs", type=Path, nargs="*", help="one or more model run directories")
    p_sc.add_argument("--runs-root", type=Path, help="parent directory whose subdirectories are model run dirs")
    p_sc.add_argument("--mode", choices=("common", "independent"), default="common", help="common denominator across models vs independent per-model")
    p_sc.add_argument("--format", choices=("table", "markdown", "json"), default="table")
    p_sc.add_argument("--out", type=Path, help="optional output file path")
    p_sc.add_argument("--manifest", type=Path, help="override manifest JSON path")

    # fetch-assets
    p_fa = subs.add_parser("fetch-assets", help="extract & verify the bundled Track I Core schedules archive")
    p_fa.add_argument("--source", default=None, help="local path or HTTP(S) URL to core_schedules.tar.gz (default: bundled)")
    p_fa.add_argument("--dest", type=Path, required=True, help="destination directory")
    p_fa.add_argument("--manifest", type=Path, help="override manifest JSON path")

    # doctor
    p_doc = subs.add_parser("doctor", help="10-second preflight check of manifest, schedules, and live policy WS server")
    p_doc.add_argument("--policy", help="live policy WebSocket URL (e.g. ws://127.0.0.1:19950)")
    p_doc.add_argument("--protocol", choices=PROTOCOLS, default="auto")
    p_doc.add_argument("--replan-steps", default="auto")
    p_doc.add_argument("--schedules-dir", type=Path, help="optional schedules directory to verify 220/220 Track I Core files")
    p_doc.add_argument("--manifest", type=Path, help="override manifest JSON path")
    p_doc.add_argument("--json", action="store_true", help="emit JSON report")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        data = load_manifest(args.manifest)
        errs = validate_manifest(data)
        if errs:
            for e in errs:
                print(f"[INVALID] {e}", file=sys.stderr)
            return 1
        print(f"[OK] {data['version']} valid: {data['counts']}")
        return 0

    if args.command == "list":
        data = load_manifest(args.manifest)
        rows = iter_cases(data, suite=args.suite, substr=args.substr)
        if args.json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
        else:
            for r in rows:
                print(f"{r['suite']:18s} {r['key']}")
            print(f"# Total: {len(rows)} cases", file=sys.stderr)
        return 0

    if args.command == "run":
        raw_rp = str(args.replan_steps).strip().lower()
        replan = None if raw_rp == "auto" else int(raw_rp)
        gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
        rt = RuntimeConfig.from_env_and_args(args)
        run_benchmark(
            out_dir=args.out,
            model_name=args.name,
            policy_urls=args.policy,
            suite=args.suite,
            seed=args.seed,
            protocol=args.protocol,
            replan_steps=replan,
            unit_quat=not args.no_unit_quat,
            ckpt_tag=args.ckpt_tag,
            gpus=gpus,
            per_gpu=args.per_gpu,
            max_retries=args.max_retries,
            timeout_s=args.timeout_s,
            substr=args.substr,
            manifest_path=args.manifest,
            runtime=rt,
            dry_run=args.dry_run,
        )
        return 0

    if args.command == "score":
        run_dirs = list(args.run_dirs)
        if args.runs_root:
            root = args.runs_root.expanduser().resolve()
            run_dirs.extend(sorted(p for p in root.iterdir() if p.is_dir()))
        if not run_dirs:
            parser.error("score requires at least one RUN_DIR or --runs-root DIR")
        card = score_run_dirs(run_dirs, mode=args.mode, manifest_path=args.manifest)
        rendered = json.dumps(card, indent=2, ensure_ascii=False) if args.format == "json" else format_table(card, markdown=(args.format == "markdown"))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered + "\n", encoding="utf-8")
            print(f"Wrote {args.format} scorecard to {args.out}")
        else:
            print(rendered)
        return 0

    if args.command == "fetch-assets":
        res = fetch_assets(args.source, args.dest, manifest_path=args.manifest)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    if args.command == "doctor":
        raw_rp = str(args.replan_steps).strip().lower()
        replan = None if raw_rp == "auto" else int(raw_rp)
        ok, rep = run_doctor(
            policy_url=args.policy,
            protocol=args.protocol,
            replan_steps=replan,
            schedules_dir=args.schedules_dir,
            manifest_path=args.manifest,
        )
        if args.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            for name, info in rep["checks"].items():
                tag = "PASS" if info.get("ok") else "FAIL"
                print(f"[{tag}] {name}: {json.dumps(info, ensure_ascii=False)}")
        return 0 if ok else 1

    return 2
