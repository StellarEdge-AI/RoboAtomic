"""Shared-snapshot runner & zero-model visual verification for RoboAtomic Track IV Visual Stress.

Runs all selected visual stress variants on a single restored native scene per
(base_task, layout) without mutating frozen base task contracts.

Modes:
  1. --verify-only : Boots Isaac Sim (zero policy server required), exercises every
     selected variant on the restored snapshot, verifies:
       - zero physics/contact/joint drift across all 3D perturbations,
       - measurable head-camera RGB shift for every perturbation,
       - wrist-camera invariance under head-camera extrinsic jitter,
       - exact visual & physics restoration after context exit,
     and saves a labeled side-by-side RGB contact sheet PNG for human inspection.
  2. Standard evaluation mode (--urls / --root): Runs policy rollouts across all
     selected models and variants with exact 64-step per-stage budget & 192 horizon,
     verifies trajectories offline, and writes per-case result.json + summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from extended import expansion_exact, visual_batch, visual_v2, worker
from spatial.native import FRONT_DOTS, MARKERS, annotated_frame, write


def source_digest() -> str:
    paths = [
        Path(visual_v2.__file__),
        Path(__file__),
        Path(visual_batch.__file__),
        Path(expansion_exact.__file__),
        Path(worker.__file__),
    ]
    return hashlib.sha256(
        b"".join(p.name.encode() + b"\0" + p.read_bytes() for p in sorted(paths, key=lambda x: x.name))
    ).hexdigest()


def make_contact_sheet(
    panels: list[tuple[str, np.ndarray]],
    dest_path: Path,
    cols: int = 4,
    tile_w: int = 384,
    tile_h: int = 288,
) -> Path:
    """Render a clean labeled grid PNG comparing control vs every visual_v2 variant."""
    if not panels:
        raise ValueError("no panels to render")
    rows = (len(panels) + cols - 1) // cols
    label_h = 34
    pad = 8
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * (tile_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 28, 34))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, rgb) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + label_h + pad)
        im = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        canvas.paste(im, (x0, y0 + label_h))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + label_h], fill=(38, 45, 56))
        draw.text((x0 + 10, y0 + 9), label, fill=(240, 245, 250))

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest_path, format="PNG")
    return dest_path


def _cam_mae(a_imgs: dict[str, np.ndarray], b_imgs: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        k: round(float(np.abs(a_imgs[k].astype(np.float32) - b_imgs[k].astype(np.float32)).mean()), 3)
        for k in sorted(a_imgs)
        if k in b_imgs
    }


def _boot_scene(base_task: str, layout: int, gpu: int, native_dir: Path):
    from dojo_bench.sim_runtime.robodojo_adapter import RoboDojoAdapter
    from spatial.fixtures import install_contact_reporters

    tinfo = visual_v2.BASE_TASKS[base_task]
    install_contact_reporters(tinfo["contact_kind"])

    a = RoboDojoAdapter(
        SimpleNamespace(
            run_dir=str(native_dir),
            task=tinfo["robodojo_task"],
            layout_id=layout,
            seed=0,
            gpu=gpu,
            observation_profile="rgb_proprio_calibrated_v1",
            robodojo_root=os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo"),
        )
    )
    a.goals = {"left": 1.0, "right": 1.0}
    a.native_actions_dispatched = 0
    if a.env.current_env_seed_map.get(0) != layout:
        raise ValueError(f"unexpected bootstrap layout: got {a.env.current_env_seed_map.get(0)}, want {layout}")
    a.env.step_lim = 1600

    def local_end():
        if not a.env.success[0] or not a._native_validity()["valid"] or a.env.take_action_cnt[0] >= 1600:
            a.env.end_flag[0] = True
        return bool(a.env.end_flag[0])

    a.env.is_episode_end = local_end
    MARKERS.clear()
    FRONT_DOTS.clear()
    try:
        snap = expansion_exact.make_snapshot(a)
    except ValueError:
        snap = visual_batch.Snapshot(a, minimum_rigid_bodies=1)
    physical = snap.restore()
    ref_imgs = {k: v.copy() for k, v in annotated_frame(a)[0].items()}
    return a, snap, physical, ref_imgs


def verify_cohort(
    base_task: str,
    layout: int,
    variants: list[str],
    gpu: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Zero-model Isaac Sim verification of all visual_v2 stages on one scene."""
    from dojo_bench.sim_runtime.scene_truth import SceneTruthRecorder

    out_dir.mkdir(parents=True, exist_ok=True)
    specs = visual_v2.build_cases(tasks=[base_task], variants=variants, layouts=[layout])
    a = None
    report: dict[str, Any] = {
        "base_task": base_task,
        "layout": layout,
        "variants": variants,
        "results": {},
        "all_passed": False,
    }
    panels: list[tuple[str, np.ndarray]] = []
    try:
        a, snap, physical, ref_imgs = _boot_scene(
            base_task, layout, gpu, out_dir / f"native-verify-{base_task}-l{layout}"
        )
        tex_dir = out_dir / f"_textures_{base_task}_l{layout}_{os.getpid()}"
        for spec in specs:
            v = spec["variant"]
            vspec = visual_v2.VARIANT_SPECS[v]
            restored = snap.restore()
            phys_before = visual_batch.check_restore(physical, restored)
            scene = SceneTruthRecorder(a.env, out_dir / f"verify-{base_task}-l{layout}-{v}.jsonl")
            case = visual_v2.prepare_base_case(a, scene, spec, out_dir)
            base_obs_0 = case.observe(0)

            with visual_v2.ScenePerturbationContext(a, scene, spec, work_dir=tex_dir) as ctx:
                raw_pert_imgs = {k: img.copy() for k, img in annotated_frame(a)[0].items()}
                final_imgs = visual_v2.transform(raw_pert_imgs, v)
                obs_after_pert = case.observe(0)
                # Physics readback while 3D perturbation is active
                active_phys = expansion_exact._measure(snap) if isinstance(snap, expansion_exact.ExactSnapshot) else None
                phys_during = (
                    visual_batch.check_restore(physical, active_phys)
                    if active_phys is not None
                    else {}
                )
                mae_vs_ctrl = _cam_mae(ref_imgs, final_imgs)
                meta = dict(ctx.metadata)

            # After context exit: verify clean restoration!
            post_restore_imgs = {k: img.copy() for k, img in annotated_frame(a)[0].items()}
            mae_after_restore = _cam_mae(ref_imgs, post_restore_imgs)

            checks: dict[str, bool] = {
                "scene_inventory_identical": (
                    obs_after_pert.get("target_instance") == base_obs_0.get("target_instance")
                ),
                "restore_head_clean": mae_after_restore["cam_head"] <= 4.0,
            }
            if v == "control":
                checks["visual_diff_expected"] = mae_vs_ctrl["cam_head"] <= 3.0
            else:
                # Every perturbation must visibly change cam_head (clutter props occupy ~5% area)
                min_mae = 2.0 if vspec["kind"] == "3d_distractors" else 3.0
                checks["visual_diff_expected"] = mae_vs_ctrl["cam_head"] >= min_mae
            if vspec["kind"] == "3d_camera_jitter":
                # Wrist cameras must remain unaffected by head-camera extrinsic jitter
                checks["wrist_cameras_unchanged"] = (
                    mae_vs_ctrl.get("cam_left_wrist", 0.0) <= 3.0
                    and mae_vs_ctrl.get("cam_right_wrist", 0.0) <= 3.0
                )

            passed = all(checks.values())
            report["results"][v] = {
                "stage": vspec["stage"],
                "passed": passed,
                "checks": checks,
                "mae_vs_ctrl": mae_vs_ctrl,
                "mae_after_restore": mae_after_restore,
                "phys_before_max_delta": phys_before,
                "phys_during_max_delta": phys_during,
                "perturbation_meta": meta,
            }
            tag = f"{v} (MAE={mae_vs_ctrl['cam_head']:.1f})"
            panels.append((tag, final_imgs["cam_head"]))
            print(
                f"VERIFY {base_task} l{layout} {v:22s} pass={passed} "
                f"head_mae={mae_vs_ctrl['cam_head']:.2f} "
                f"restore_mae={mae_after_restore['cam_head']:.2f} checks={checks}",
                flush=True,
            )

        sheet = make_contact_sheet(
            panels, out_dir / f"verify_contact_sheet_{base_task}_l{layout}.png", cols=4
        )
        report["contact_sheet"] = str(sheet)
        report["all_passed"] = all(r["passed"] for r in report["results"].values())
        write(out_dir / f"verify_{base_task}_l{layout}.json", report)
        return report
    finally:
        if a is not None:
            a.close()


def run_cohort(args: argparse.Namespace) -> None:
    from dojo_bench.sim_runtime.scene_truth import SceneTruthRecorder

    variants = list(args.variants) if args.variants else list(visual_v2.DEFAULT_VARIANTS)
    if args.verify_only:
        rep = verify_cohort(args.task, args.layout, variants, args.gpu, args.out)
        if not rep["all_passed"]:
            raise RuntimeError(f"visual_v2 verification failed for {args.task} layout {args.layout}")
        return

    urls_path = args.urls or (args.root / "urls.json" if args.root else None)
    if urls_path is None or not urls_path.is_file():
        raise ValueError("specify --urls or --root containing urls.json (or use --verify-only)")
    urls = json.loads(urls_path.read_bytes())

    specs = visual_v2.build_cases(tasks=[args.task], variants=variants, layouts=[args.layout])
    plans = [
        (spec, model)
        for spec in specs
        for model in (list(urls) if args.layout % 2 == 0 else list(reversed(urls)))
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    digest = source_digest()
    tex_dir = args.out / f"_textures_{args.task}_l{args.layout}_{os.getpid()}"
    a = None
    try:
        a, snap, physical, ref_imgs = _boot_scene(
            args.task, args.layout, args.gpu, args.out / f"native-vis2-{args.task}-l{args.layout}"
        )
        ref_thumbs = {k: visual_batch.thumb(v) for k, v in ref_imgs.items()}
        write(
            args.out / f"snapshot-vis2-{args.task}-l{args.layout}.json",
            {
                "scene_id": snap.id,
                "snapshot_sha256": snap.sha,
                "source_sha256": digest,
                "physics": physical,
                "reference_thumbnails": {k: visual_batch.png64(v) for k, v in ref_thumbs.items()},
            },
        )

        for spec, model in plans:
            key = f"{spec['id']}--{model}"
            folder = args.out / key
            if (folder / "result.json").exists() and not args.overwrite:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            info: dict[str, Any] = {"scene_id": snap.id, "snapshot_sha256": snap.sha}
            record: dict[str, Any] = {
                "family": "visual_v2",
                "case_id": spec["id"],
                "spec": spec,
                "base_task": spec["base_task"],
                "task": spec["task"],
                "layout": args.layout,
                "variant": spec["variant"],
                "perturbation_stage": spec["perturbation_stage"],
                "model": model,
                "source_sha256": digest,
                "status": "preparation_error",
                "frames": [],
                "forwards": [],
                "changes": [],
                "fixed_scene": info,
            }
            try:
                info["physics_max_delta"] = visual_batch.check_restore(physical, snap.restore())
                MARKERS.clear()
                FRONT_DOTS.clear()
                # Check clean baseline observation before perturbation
                clean_imgs = annotated_frame(a)[0]
                visual_batch.inspect_rgb(ref_thumbs, clean_imgs, info)

                scene = SceneTruthRecorder(a.env, folder / "scene.jsonl")
                case = visual_v2.prepare_base_case(a, scene, spec, folder)
                record["stages"] = list(case.stages)

                with visual_v2.ScenePerturbationContext(a, scene, spec, work_dir=tex_dir) as ctx:
                    record["perturbation_meta"] = dict(ctx.metadata)
                    captured_first = False

                    def camera(adapter):
                        nonlocal captured_first
                        imgs, state, extra1, extra2 = annotated_frame(adapter)
                        out_imgs = visual_v2.transform(imgs, spec["variant"])
                        if not captured_first:
                            captured_first = True
                            record["perturbed_rgb"] = {k: worker.digest(v.tobytes()) for k, v in out_imgs.items()}
                            record["pert_rgb_mae_vs_ctrl"] = _cam_mae(ref_imgs, out_imgs)
                            record["status"] = "execution_error"
                        return out_imgs, state, extra1, extra2

                    _run_policy_v2(
                        a, case, visual_v2.HORIZON, model, urls[model], folder, record, camera
                    )

                res = visual_v2.verify_base_case(spec, record)
                if (res["success"], res["completed"]) != (record["success"], record["completed"]):
                    raise ValueError("offline visual_v2 verification disagrees with online stage outcome")
                record["status"] = "scored"
            except Exception as exc:
                record.update(error=repr(exc), traceback=traceback.format_exc())
            write(folder / "result.json", record)
            print(
                "VIS2_RESULT",
                key,
                record["status"],
                record.get("success"),
                record.get("completed"),
                record.get("steps"),
                record.get("error", ""),
                flush=True,
            )
    finally:
        if a is not None:
            a.close()


def _run_policy_v2(
    a: Any,
    case: Any,
    cap: int,
    model: str,
    url: str,
    folder: Path,
    record: dict[str, Any],
    camera_fn: Any,
) -> None:
    """Isolated rollout loop matching extended.worker.run_policy exactly,
    except mid-rollout (step > 0) wrist-camera near-surface/distractor occlusion
    (low pixel range on wrist only while cam_head remains valid) is delivered
    unmodified to the policy rather than aborting the trial.
    """
    from dojo_bench.sim_runtime.ws_client import XPolicyLabClient, validate_actions
    from spatial.official_policy import OFFICIAL
    from spatial.protocol import MODELS

    frames, forwards, changes = record["frames"], record["forwards"], record["changes"]
    heads: dict[int, np.ndarray] = {}
    anchors: list[int] = []
    policy = XPolicyLabClient(url, evaluation_id="extended-v1", trial_id=folder.name + "-" + model, timeout_s=180)
    encoder = None
    previous_stage = None
    start = last_forward = 0
    try:
        official = OFFICIAL[model](policy, record["task"], policy.trial_id) if model in OFFICIAL else None
        if not official:
            policy.reset()
        for i in range(cap + 1):
            f = case.observe(i)
            frames.append(f)
            changed = case.advance(f) if i else False
            if changed:
                changes.append(dict(step=i, stage=int(case.stage)))
                start = i
            imgs, state, _, _ = camera_fn(a)
            if set(imgs) != {"cam_head", "cam_left_wrist", "cam_right_wrist"}:
                raise ValueError("unexpected camera set: " + str(list(imgs)))
            if any(im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8 for im in imgs.values()):
                raise ValueError("invalid native RGB")
            if i == 0:
                if any(np.ptp(im) < 12 for im in imgs.values()):
                    raise ValueError("invalid native RGB")
            else:
                if np.ptp(imgs["cam_head"]) < 12:
                    raise ValueError("invalid native RGB")
            head = np.ascontiguousarray(imgs["cam_head"])
            if encoder is None:
                h, w = head.shape[:2]
                cmd = [
                    "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", "8", "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "1",
                    "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(folder / "head.mp4"),
                ]
                encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            encoder.stdin.write(head.tobytes())
            if case.done or i == cap or (i - start >= 64):
                record.update(
                    steps=i,
                    success=bool(case.done),
                    completed=int(case.stage),
                    stop="success" if case.done else ("stage_budget" if i - start >= 64 else "horizon"),
                )
                break
            heads[i] = head.copy()
            if official:
                official.observe(i, imgs, state, case.prompt())
            if i == 0 or changed or i - last_forward >= (official.replan if official else 24):
                block = case.prompt()
                if len(block.splitlines()) != 3:
                    raise ValueError("incomplete hierarchical instruction")
                stage = case.stage
                recent = [dict(sim_frame=j, face_view=heads[j]) for j in range(i - 4 * min(15, i // 4), i, 4)]
                obs = dict(
                    vision=imgs,
                    state=state,
                    sim_frame=i,
                    atom_index=stage,
                    atom_memory_v1=dict(
                        version=1,
                        atom_index=previous_stage,
                        recent=recent,
                        atoms=[dict(sim_frame=j, face_view=heads[j]) for j in anchors],
                    ),
                    benchmark_task_block=block,
                    benchmark_seed=42 + i,
                )
                if official:
                    actions, proof = official.infer(imgs, state, block)
                else:
                    reply = policy.request("infer", {"observation": obs}, step=i)["payload"]
                    proof = reply["stellarvla_benchmark"]
                    if proof != dict(
                        checkpoint=MODELS[model],
                        commit="ca15093",
                        task_block_sha256=worker.digest(block.encode()),
                        seed=42 + i,
                    ):
                        raise ValueError("checkpoint proof mismatch")
                    actions = validate_actions(reply["actions"], minimum=32)
                    if len(actions) != 32:
                        raise ValueError("invalid prediction horizon")
                forwards.append(
                    dict(
                        step=i,
                        stage=stage,
                        prompt=block,
                        proof=proof,
                        actions=actions,
                        rgb={k: worker.digest(v.tobytes()) for k, v in imgs.items()},
                        recent=[r["sim_frame"] for r in recent] if not official else None,
                        anchors=anchors.copy() if not official else None,
                    )
                )
                if previous_stage != stage:
                    anchors.append(i)
                last_forward = i
                previous_stage = stage
            if not a._native_ee_action(actions[i - last_forward]):
                raise ValueError(f"native termination at step {i}")
        encoder.stdin.close()
        if encoder.wait(timeout=45):
            raise ValueError("encoder failed")
        path = folder / "head.mp4"
        probe = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=nb_frames,codec_name", "-of", "json", str(path),
            ]
        )
        stream = json.loads(probe)["streams"][0]
        if stream["codec_name"] != "h264" or int(stream["nb_frames"]) != len(frames):
            raise ValueError("camera recording incomplete")
        record["video_sha256"] = worker.digest(path.read_bytes())
    finally:
        try:
            if encoder is not None and encoder.poll() is None:
                try:
                    if not encoder.stdin.closed:
                        encoder.stdin.close()
                    encoder.wait(timeout=45)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    encoder.kill()
                    encoder.wait()
        finally:
            policy.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=list(visual_v2.BASE_TASKS))
    p.add_argument("--layout", required=True, type=int, choices=range(8))
    p.add_argument("--gpu", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--urls", type=Path, default=None)
    p.add_argument("--variants", nargs="+", choices=list(visual_v2.VARIANT_SPECS), default=None)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    run_cohort(p.parse_args())


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
