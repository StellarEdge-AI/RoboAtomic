"""RoboAtomic Track IV Visual Robustness: high-baseline tasks + 2D/3D visual perturbations.

Staged perturbations built cleanly on top of frozen task contracts:

  Stage 1 — High-baseline base tasks + 2D photometric shifts
      Base tasks: put_bottles_into_dustbin (18/18 clean pass),
                  arrange_largest_number (15/18 clean pass),
                  bowl_pickup / stack_bowls (13/18 clean pass).
      2D variants: control, exposure_low, warm_white_balance, grayscale.
      Dual metrics: Joint Success P(ctrl & pert) AND Retention P(pert | ctrl).

  Stage 2 — 3D Tabletop Texture & Background Shift (visual-only USD binding)
      Variants: table_dark_slate, table_checker_cloth, table_linen_blue.

  Stage 3 — 3D Visual Clutter / Distractor Injection (visual-only USD props)
      Variant: distractors_clutter (3 real RoboDojo clutter assets placed in
      guaranteed collision-free tabletop zones outside /World/envs/env_0).

  Stage 4 — Mild Head-Camera Extrinsic / Viewpoint Jitter (cam_head only)
      Variants: camera_jitter_mild, camera_jitter_elevated.

Every 3D scene perturbation is strictly visual-only, guarantees zero physics /
contact / semantic-inventory drift, and provides an exact restore() handle.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from extended import expansion_long, pickup_case, visual_case


HORIZON = 192
STAGE_BUDGET = 64

# ---------------------------------------------------------------------------
# Stage 1: Base Task Registry (High-Baseline-Pass Tasks)
# ---------------------------------------------------------------------------

BASE_TASKS: dict[str, dict[str, Any]] = {
    "put_bottles_into_dustbin": {
        "robodojo_task": "put_bottles_into_dustbin",
        "adapter_kind": "expansion_long",
        "contact_kind": expansion_long.CONTACT_KIND,
        "layouts": (0, 1, 2, 3),
        "stages": expansion_long.RECIPES["put_bottles_into_dustbin"][2],
        "label": "瓶子投入垃圾桶",
        "forbidden_clutter": ("bottle", "dustbin"),
    },
    "arrange_largest_number": {
        "robodojo_task": "arrange_largest_number",
        "adapter_kind": "expansion_long",
        "contact_kind": expansion_long.CONTACT_KIND,
        "layouts": (0, 1, 2, 3),
        "stages": expansion_long.RECIPES["arrange_largest_number"][2],
        "label": "最大数字放置垫上",
        "forbidden_clutter": ("number", "cube_cushion"),
    },
    "bowl_pickup": {
        "robodojo_task": pickup_case.TASK,  # stack_bowls
        "adapter_kind": "pickup_case",
        "contact_kind": pickup_case.CONTACT_KIND,
        "layouts": (0, 1, 2, 3),
        "stages": pickup_case.STAGES,
        "label": "桌面左碗抓取抬起",
        "forbidden_clutter": ("bowl", "wine_bowl"),
    },
}

# ---------------------------------------------------------------------------
# Variant Catalog across Stages 1-4
# ---------------------------------------------------------------------------

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    # Anchor
    "control": {
        "stage": "control",
        "kind": "none",
        "label": "原图对照",
        "scene_3d": False,
    },
    # Stage 1: 2D Photometric lighting and color-temperature shifts
    "exposure_low": {
        "stage": "photometric",
        "kind": "2d_lut",
        "label": "低曝光 (-1 EV)",
        "scene_3d": False,
    },
    "warm_white_balance": {
        "stage": "photometric",
        "kind": "2d_lut",
        "label": "暖色温白平衡",
        "scene_3d": False,
    },
    "grayscale": {
        "stage": "photometric",
        "kind": "2d_gray",
        "label": "去色灰度",
        "scene_3d": False,
    },
    "exposure_dark": {
        "stage": "photometric",
        "kind": "2d_photometric_ext",
        "label": "强暗光 (-2.0 EV + 传感器噪点)",
        "scene_3d": False,
        "linear_gains": (0.25, 0.25, 0.25),
        "noise_std": 4.0,
        "contrast": 1.0,
    },
    "exposure_overexposed": {
        "stage": "photometric",
        "kind": "2d_photometric_ext",
        "label": "强过曝高光 (+1.5 EV)",
        "scene_3d": False,
        "linear_gains": (2.8, 2.8, 2.8),
        "noise_std": 0.0,
        "contrast": 1.0,
    },
    "color_shift_cool": {
        "stage": "photometric",
        "kind": "2d_photometric_ext",
        "label": "强冷色偏 + 高对比度",
        "scene_3d": False,
        "linear_gains": (0.58, 1.18, 1.55),
        "noise_std": 0.0,
        "contrast": 1.25,
    },
    # Stage 2: 3D Tabletop Texture & Background Shift
    "table_dark_slate": {
        "stage": "table_texture",
        "kind": "3d_table_material",
        "label": "深灰板岩桌面",
        "scene_3d": True,
        "diffuse_rgb": (0.11, 0.13, 0.16),
        "roughness": 0.78,
        "metallic": 0.05,
        "pattern": None,
        "mdl_relpath": None,
    },
    "table_checker_cloth": {
        "stage": "table_texture",
        "kind": "3d_table_material",
        "label": "格子桌布纹理",
        "scene_3d": True,
        "diffuse_rgb": (0.76, 0.72, 0.66),
        "roughness": 0.85,
        "metallic": 0.0,
        "pattern": "checker",
        "checker_colors": ((214, 198, 174), (62, 88, 118)),
        "checker_cells": 10,
        "mdl_relpath": None,
    },
    "table_busy_plaid": {
        "stage": "table_texture",
        "kind": "3d_table_material",
        "label": "高密彩色苏格兰格纹桌布",
        "scene_3d": True,
        "diffuse_rgb": (0.55, 0.32, 0.28),
        "roughness": 0.86,
        "metallic": 0.0,
        "pattern": "plaid",
        "mdl_relpath": None,
    },
    "table_linen_blue": {
        "stage": "table_texture",
        "kind": "3d_table_material",
        "label": "蓝色亚麻桌布",
        "scene_3d": True,
        "diffuse_rgb": (0.18, 0.30, 0.48),
        "roughness": 0.88,
        "metallic": 0.0,
        "pattern": "linen",
        "mdl_relpath": "Material/Base/Textiles/Linen_Blue.mdl",
    },
    # Stage 3: 3D Visual Clutter / Distractor Injection
    "distractors_clutter": {
        "stage": "distractors",
        "kind": "3d_distractors",
        "label": "桌面干扰物注入 (4件·远距)",
        "scene_3d": True,
        "count": 4,
        "near_ring_count": 0,
        "preferred_categories": (
            "cup",
            "book",
            "box",
            "can",
            "calculator",
            "apple",
            "candle",
            "minecraft_blocks",
        ),
        "min_obj_clearance_m": 0.13,
        "min_corridor_clearance_m": 0.10,
        "min_hand_clearance_m": 0.12,
        "min_prop_spacing_m": 0.12,
        "target_max_extent_m": 0.115,
    },
    "distractors_dense_near": {
        "stage": "distractors",
        "kind": "3d_distractors",
        "label": "密集近目标干扰物注入 (6件)",
        "scene_3d": True,
        "count": 6,
        "near_ring_count": 3,
        "near_ring_min_m": 0.085,
        "near_ring_max_m": 0.155,
        "preferred_categories": (
            "cup",
            "book",
            "box",
            "can",
            "calculator",
            "apple",
            "candle",
            "minecraft_blocks",
            "coffee_bag",
            "cereal",
        ),
        "min_obj_clearance_m": 0.082,
        "min_corridor_clearance_m": 0.070,
        "min_hand_clearance_m": 0.085,
        "min_prop_spacing_m": 0.095,
        "target_max_extent_m": 0.110,
    },
    # Stage 4: Head-Camera Extrinsic / Viewpoint Jitter
    # Keep dy >= 0 and dz >= 0 across all layout parities so the head camera
    # never shifts backward/downward into the robot's black chest mounting bezel.
    "camera_jitter_mild": {
        "stage": "camera_jitter",
        "kind": "3d_camera_jitter",
        "label": "轻度头相机视角微扰 (~3cm/4°)",
        "scene_3d": True,
        "translation_m": (0.024, 0.012, 0.015),
        "euler_deg": (2.0, -2.5, 2.0),
    },
    "camera_jitter_strong": {
        "stage": "camera_jitter",
        "kind": "3d_camera_jitter",
        "label": "中强头相机视角微扰 (~5.5cm/7.5°)",
        "scene_3d": True,
        "translation_m": (0.042, 0.022, 0.032),
        "euler_deg": (4.5, -5.0, 3.5),
    },
    "camera_jitter_elevated": {
        "stage": "camera_jitter",
        "kind": "3d_camera_jitter",
        "label": "高位头相机视角微扰",
        "scene_3d": True,
        "translation_m": (-0.020, 0.018, 0.030),
        "euler_deg": (3.0, 2.0, -1.5),
    },
}

DEFAULT_VARIANTS: tuple[str, ...] = (
    "control",
    "exposure_dark",
    "exposure_overexposed",
    "color_shift_cool",
    "table_checker_cloth",
    "table_busy_plaid",
    "distractors_dense_near",
    "camera_jitter_mild",
    "camera_jitter_strong",
)

STAGES_ORDER: tuple[str, ...] = (
    "photometric",
    "table_texture",
    "distractors",
    "camera_jitter",
)


def build_cases(
    tasks: tuple[str, ...] | list[str] | None = None,
    variants: tuple[str, ...] | list[str] | None = None,
    layouts: tuple[int, ...] | list[int] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic Visual v2 case specifications."""
    chosen_tasks = tuple(tasks) if tasks is not None else tuple(BASE_TASKS)
    chosen_variants = tuple(variants) if variants is not None else DEFAULT_VARIANTS
    cases: list[dict[str, Any]] = []
    for task_key in chosen_tasks:
        if task_key not in BASE_TASKS:
            raise ValueError(f"unknown visual_v2 base task: {task_key}")
        tinfo = BASE_TASKS[task_key]
        chosen_layouts = tuple(layouts) if layouts is not None else tinfo["layouts"]
        for layout in chosen_layouts:
            group = f"vis2-{task_key.replace('_', '-')}-l{layout}"
            for variant in chosen_variants:
                if variant not in VARIANT_SPECS:
                    raise ValueError(f"unknown visual_v2 variant: {variant}")
                vspec = VARIANT_SPECS[variant]
                cases.append(
                    {
                        "id": f"{group}-{variant}",
                        "group": group,
                        "base_task": task_key,
                        "task": tinfo["robodojo_task"],
                        "adapter_kind": tinfo["adapter_kind"],
                        "contact_kind": tinfo["contact_kind"],
                        "layout": int(layout),
                        "variant": variant,
                        "perturbation_stage": vspec["stage"],
                        "scene_3d": bool(vspec["scene_3d"]),
                        "label": f"{tinfo['label']} · {vspec['label']}",
                    }
                )
    return cases


CASES = build_cases()


# ---------------------------------------------------------------------------
# Stage 1: 2D Photometric Image Transform
# ---------------------------------------------------------------------------

_EXT_LUTS: dict[str, np.ndarray] = {}


def _get_ext_lut(variant: str) -> np.ndarray:
    if variant not in _EXT_LUTS:
        gains = tuple(VARIANT_SPECS[variant]["linear_gains"])
        _EXT_LUTS[variant] = visual_case._rgb_lut(gains)
    return _EXT_LUTS[variant]


def transform(imgs: dict[str, np.ndarray], variant: str) -> dict[str, np.ndarray]:
    """Apply 2D photometric transform (or pass-through for control / 3D variants)."""
    if variant not in VARIANT_SPECS or not imgs:
        raise ValueError(f"unknown visual_v2 variant or empty imgs: {variant}")
    vspec = VARIANT_SPECS[variant]
    kind = vspec["kind"]
    if kind == "2d_lut":
        return visual_case.transform(imgs, variant)
    out: dict[str, np.ndarray] = {}
    channels = np.arange(3)
    for name, arr in imgs.items():
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"invalid RGB8 camera {name}: {arr.shape} {arr.dtype}")
        if kind == "2d_gray":
            out[name] = np.asarray(Image.fromarray(arr).convert("L").convert("RGB")).copy()
        elif kind == "2d_photometric_ext":
            lut = _get_ext_lut(variant)
            shifted = lut[arr, channels].astype(np.float32)
            contrast = float(vspec.get("contrast", 1.0))
            if abs(contrast - 1.0) > 1e-6:
                shifted = (shifted - 127.5) * contrast + 127.5
            noise_std = float(vspec.get("noise_std", 0.0))
            if noise_std > 0.0:
                # Deterministic per-frame sensor noise seeded from image digest + camera name
                h = int(hashlib.blake2b(arr[::16, ::16].tobytes() + name.encode(), digest_size=4).hexdigest(), 16)
                rng = np.random.default_rng(h)
                shifted = shifted + rng.normal(0.0, noise_std, size=shifted.shape).astype(np.float32)
            out[name] = np.clip(np.rint(shifted), 0, 255).astype(np.uint8)
        else:
            out[name] = arr
    return out


# ---------------------------------------------------------------------------
# Stage 1: Unified Base Task Case Preparation & Offline Verification
# ---------------------------------------------------------------------------

def prepare_base_case(adapter, scene, spec: dict[str, Any], folder: Path):
    """Prepare the underlying high-baseline physical manipulation task."""
    base_task = spec["base_task"]
    if base_task not in BASE_TASKS:
        raise ValueError(f"unknown base_task: {base_task}")
    tinfo = BASE_TASKS[base_task]
    if tinfo["adapter_kind"] == "expansion_long":
        return expansion_long.Chain(adapter, scene, tinfo["robodojo_task"])
    if tinfo["adapter_kind"] == "pickup_case":
        return pickup_case.Pickup(adapter, scene)
    raise ValueError(f"unsupported adapter_kind: {tinfo['adapter_kind']}")


def verify_base_case(spec: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Independently verify recorded trajectory against frozen base-task logic."""
    base_task = spec["base_task"]
    tinfo = BASE_TASKS[base_task]
    if tinfo["adapter_kind"] == "expansion_long":
        return expansion_long.verify({"task": tinfo["robodojo_task"]}, record)
    if tinfo["adapter_kind"] == "pickup_case":
        frames = record.get("frames", [])
        if not frames:
            raise ValueError("empty pickup trajectory")
        stages = list(pickup_case.STAGES)
        stage, streak, done = 0, 0, False
        changes = []
        for f in frames[1:]:
            if done:
                break
            passed = bool(f[("ready", "grasped", "lifted")[stage]])
            streak = streak + 1 if passed else 0
            if streak >= pickup_case.WINDOWS[stage]:
                stage += 1
                streak = 0
                done = stage == len(stages)
                changes.append({"step": f["step"], "stage": stage})
        if changes != record.get("changes", []) or (done, stage) != (
            bool(record.get("success")),
            int(record.get("completed", 0)),
        ):
            raise ValueError("pickup replay disagrees with recorded stage outcome")
        return {
            "success": done,
            "completed": stage,
            "summary": f"{stage}/{len(stages)} 阶段",
        }
    raise ValueError(f"unsupported adapter_kind: {tinfo['adapter_kind']}")


# ---------------------------------------------------------------------------
# Stage 2: 3D Tabletop Texture & Background Shift (Pure Texture Gen + USD)
# ---------------------------------------------------------------------------

def generate_procedural_texture_png(
    variant: str,
    dest_path: Path,
    size: int = 512,
) -> Path:
    """Create a deterministic procedural tabletop texture PNG on disk."""
    spec = VARIANT_SPECS[variant]
    pattern = spec.get("pattern")
    img = np.zeros((size, size, 3), dtype=np.uint8)
    if pattern == "checker":
        c0 = np.array(spec.get("checker_colors", ((214, 198, 174), (62, 88, 118)))[0], dtype=np.int16)
        c1 = np.array(spec.get("checker_colors", ((214, 198, 174), (62, 88, 118)))[1], dtype=np.int16)
        cells = int(spec.get("checker_cells", 10))
        yy, xx = np.indices((size, size))
        cx = (xx * cells) // size
        cy = (yy * cells) // size
        mask = ((cx + cy) % 2) == 0
        # Subtle woven fabric grain
        weave = (((xx % 4) == 0).astype(np.int16) - ((yy % 4) == 0).astype(np.int16)) * 5
        arr = np.where(mask[..., None], c0[None, None, :], c1[None, None, :]) + weave[..., None]
        img = np.clip(arr, 0, 255).astype(np.uint8)
    elif pattern == "plaid":
        # High-frequency colorful woven tartan/plaid tablecloth (strong figure-ground test)
        yy, xx = np.indices((size, size))
        # Base warm crimson/olive/navy tartan bands
        arr = np.full((size, size, 3), (185, 58, 52), dtype=np.float32)
        px = xx % 64
        py = yy % 64
        # Broad navy stripes
        nav_x = (px >= 12) & (px < 30)
        nav_y = (py >= 12) & (py < 30)
        arr = np.where(nav_x[..., None], 0.55 * arr + 0.45 * np.array([28, 54, 96]), arr)
        arr = np.where(nav_y[..., None], 0.55 * arr + 0.45 * np.array([28, 54, 96]), arr)
        # Forest green secondary bands
        grn_x = (px >= 42) & (px < 54)
        grn_y = (py >= 42) & (py < 54)
        arr = np.where(grn_x[..., None], 0.55 * arr + 0.45 * np.array([34, 108, 62]), arr)
        arr = np.where(grn_y[..., None], 0.55 * arr + 0.45 * np.array([34, 108, 62]), arr)
        # Crisp bright yellow & white accent overchecks
        yel = ((px >= 20) & (px < 23)) | ((py >= 20) & (py < 23))
        wht = ((px >= 47) & (px < 49)) | ((py >= 47) & (py < 49))
        arr = np.where(yel[..., None], np.array([235, 206, 78]), arr)
        arr = np.where(wht[..., None], np.array([232, 232, 224]), arr)
        # Diagonal twill weave texture
        twill = ((((xx + yy) % 4) == 0).astype(np.float32) - 0.25) * 14.0
        img = np.clip(arr + twill[..., None], 0, 255).astype(np.uint8)
    elif pattern == "linen":
        base = np.array([int(round(255 * c)) for c in spec["diffuse_rgb"]], dtype=np.int16)
        rng = np.random.default_rng(20261216)
        yy, xx = np.indices((size, size))
        warp = (np.sin(xx * 0.9) * 8 + np.sin(yy * 0.9) * 8).astype(np.int16)
        grain = rng.integers(-6, 7, size=(size, size, 1), dtype=np.int16)
        img = np.clip(base[None, None, :] + warp[..., None] + grain, 0, 255).astype(np.uint8)
    else:
        base = np.array([int(round(255 * c)) for c in spec["diffuse_rgb"]], dtype=np.uint8)
        img[:, :] = base
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.stem}.{random.randint(100000, 999999)}.png")
    Image.fromarray(img, mode="RGB").save(tmp_path, format="PNG")
    tmp_path.replace(dest_path)
    return dest_path


def _find_table_prims(stage, adapter=None) -> list[Any]:
    """Locate the table root prim(s) in the active USD stage without touching task objects."""
    found: list[Any] = []
    seen: set[str] = set()

    # 1. Check RoboDojo scene_manager attributes if exposed
    if adapter is not None:
        sm = getattr(getattr(adapter, "env", None), "scene_manager", None)
        for attr in ("tables", "table", "table_objects"):
            val = getattr(sm, attr, None)
            if val is None:
                continue
            items = val if isinstance(val, (list, tuple)) else (list(val.values()) if isinstance(val, dict) else [val])
            for item in items:
                if isinstance(item, (list, tuple)):
                    sub_items = item
                else:
                    sub_items = [item]
                for obj in sub_items:
                    p = getattr(obj, "prim_path", None)
                    if p:
                        prim = stage.GetPrimAtPath(str(p))
                        if prim.IsValid() and str(prim.GetPath()) not in seen:
                            found.append(prim)
                            seen.add(str(prim.GetPath()))

    if found:
        return found

    # 2. Fallback: scan /World/envs/env_0 for table prims (avoid robot/clutter/distractors)
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World/envs/env_0/"):
            continue
        parts = path.split("/")
        # Typical path: /World/envs/env_0/table or /World/envs/env_0/Table or /World/envs/env_0/scene/table
        if any(seg.lower() == "table" or seg.lower().startswith("table_") for seg in parts[4:6]):
            root_path = "/".join(parts[:5]) if parts[4].lower().startswith("table") else "/".join(parts[:6])
            root_prim = stage.GetPrimAtPath(root_path)
            if root_prim.IsValid() and root_path not in seen:
                found.append(root_prim)
                seen.add(root_path)
    return found


class TableMaterialPerturber:
    """Visual-only USD material swap on the tabletop with exact binding restoration."""

    SCOPE_PATH = "/World/VisualV2Materials"

    def __init__(self, adapter, variant: str, work_dir: Path | None = None):
        if variant not in VARIANT_SPECS or VARIANT_SPECS[variant]["kind"] != "3d_table_material":
            raise ValueError(f"not a table material variant: {variant}")
        self.adapter = adapter
        self.variant = variant
        self.spec = VARIANT_SPECS[variant]
        self.work_dir = work_dir or Path(tempfile.gettempdir()) / "visual_v2_textures"
        self._saved_bindings: list[tuple[str, str | None, str | None]] = []
        self._applied = False
        self._mat_path: str | None = None
        self._meta: dict[str, Any] = {}

    def apply(self) -> dict[str, Any]:
        from pxr import Gf, Sdf, Usd, UsdShade
        import omni.usd

        if self._applied:
            return dict(self._meta)
        stage = omni.usd.get_context().get_stage()
        table_roots = _find_table_prims(stage, self.adapter)
        if not table_roots:
            raise RuntimeError("TableMaterialPerturber: could not locate table prim in USD stage")

        # Ensure scope exists cleanly
        if stage.GetPrimAtPath(self.SCOPE_PATH).IsValid():
            stage.RemovePrim(self.SCOPE_PATH)
        stage.DefinePrim(self.SCOPE_PATH, "Scope")

        mat_path = f"{self.SCOPE_PATH}/{self.variant}"
        material = UsdShade.Material.Define(stage, mat_path)
        shader_path = f"{mat_path}/PreviewSurface"
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")
        r, g, b = self.spec["diffuse_rgb"]
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(self.spec.get("roughness", 0.8)))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(self.spec.get("metallic", 0.0)))

        texture_file: str | None = None
        if self.spec.get("pattern") in ("checker", "linen", "plaid"):
            png_path = generate_procedural_texture_png(
                self.variant, self.work_dir / f"{self.variant}.png", size=512
            )
            texture_file = str(png_path)
            st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/STReader")
            st_reader.CreateIdAttr("UsdPrimvarReader_float2")
            st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

            uv_xform = UsdShade.Shader.Define(stage, f"{mat_path}/UVTransform")
            uv_xform.CreateIdAttr("UsdTransform2d")
            uv_xform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
            uv_xform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(3.0, 3.0))
            uv_out = uv_xform.CreateOutput("result", Sdf.ValueTypeNames.Float2)

            tex = UsdShade.Shader.Define(stage, f"{mat_path}/DiffuseTexture")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_file))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
            tex_rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_rgb)
        else:
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(float(r), float(g), float(b)))

        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        # Also check if an explicit MDL asset exists (for table_linen_blue)
        used_mdl: str | None = None
        mdl_rel = self.spec.get("mdl_relpath")
        if mdl_rel:
            mdl_abs = Path(os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")) / "Assets" / mdl_rel
            if mdl_abs.is_file():
                try:
                    mdl_shader = UsdShade.Shader.Define(stage, f"{mat_path}/MdlShader")
                    mdl_shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
                    mdl_shader.SetSourceAsset(Sdf.AssetPath(str(mdl_abs)), "mdl")
                    mdl_shader.SetSourceAssetSubIdentifier(mdl_abs.stem, "mdl")
                    material.CreateSurfaceOutput("mdl").ConnectToSource(mdl_shader.ConnectableAPI(), "out")
                    material.CreateDisplacementOutput("mdl").ConnectToSource(mdl_shader.ConnectableAPI(), "out")
                    material.CreateVolumeOutput("mdl").ConnectToSource(mdl_shader.ConnectableAPI(), "out")
                    used_mdl = str(mdl_abs)
                except Exception:
                    used_mdl = None

        # Snapshot original bindings on table roots + Mesh/GeomSubset descendants, then bind
        target_prims: list[Any] = []
        seen_paths: set[str] = set()
        for root in table_roots:
            for p in Usd.PrimRange(root):
                ps = str(p.GetPath())
                if ps in seen_paths:
                    continue
                if p == root or p.GetTypeName() in ("Mesh", "GeomSubset"):
                    target_prims.append(p)
                    seen_paths.add(ps)

        self._saved_bindings.clear()
        for prim in target_prims:
            binding_api = UsdShade.MaterialBindingAPI(prim)
            direct = binding_api.GetDirectBinding()
            prev_mat = str(direct.GetMaterialPath()) if direct.GetMaterialPath() else None
            rel = binding_api.GetDirectBindingRel()
            prev_strength = UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(rel) if rel else None
            self._saved_bindings.append((str(prim.GetPath()), prev_mat, prev_strength))

            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material,
                bindingStrength=UsdShade.Tokens.strongerThanDescendants,
            )

        self._mat_path = mat_path
        self._applied = True
        self._meta = {
            "variant": self.variant,
            "material_path": mat_path,
            "bound_prims": len(self._saved_bindings),
            "table_roots": [str(r.GetPath()) for r in table_roots],
            "texture_file": texture_file,
            "mdl_asset": used_mdl,
        }
        return dict(self._meta)

    def restore(self) -> None:
        if not self._applied:
            return
        from pxr import UsdShade
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        for prim_path, prev_mat, prev_strength in self._saved_bindings:
            prim = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                continue
            api = UsdShade.MaterialBindingAPI(prim)
            if prev_mat:
                orig_mat = UsdShade.Material(stage.GetPrimAtPath(prev_mat))
                if orig_mat:
                    strength = prev_strength or UsdShade.Tokens.fallbackStrength
                    api.Bind(orig_mat, bindingStrength=strength)
                else:
                    api.UnbindDirectBinding()
            else:
                api.UnbindDirectBinding()
        if stage.GetPrimAtPath(self.SCOPE_PATH).IsValid():
            stage.RemovePrim(self.SCOPE_PATH)
        self._saved_bindings.clear()
        self._applied = False


# ---------------------------------------------------------------------------
# Stage 3: 3D Visual Clutter / Distractor Injection (Pure Planner + USD)
# ---------------------------------------------------------------------------

def _point_to_segment_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _object_xy_radius(obj: dict[str, Any]) -> float:
    lo = np.asarray(obj.get("bbox_local_min_m", [-0.04, -0.04, -0.04]), dtype=float)
    hi = np.asarray(obj.get("bbox_local_max_m", [0.04, 0.04, 0.04]), dtype=float)
    half = 0.5 * (hi - lo)
    return float(math.hypot(float(half[0]), float(half[1])))


def plan_distractor_placements(
    *,
    table_bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    table_top_z: float,
    existing_objects: list[dict[str, Any]],
    hand_positions_xy: list[tuple[float, float]],
    corridor_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
    count: int = 3,
    near_ring_count: int = 0,
    near_ring_min_m: float = 0.085,
    near_ring_max_m: float = 0.155,
    min_obj_clearance_m: float = 0.14,
    min_corridor_clearance_m: float = 0.11,
    min_hand_clearance_m: float = 0.12,
    min_prop_spacing_m: float = 0.12,
    edge_margin_m: float = 0.08,
    seed_key: str = "default",
) -> list[dict[str, Any]]:
    """Deterministically plan collision-free, camera-visible tabletop clutter placements.

    When `near_ring_count > 0`, prioritizes placing up to `near_ring_count` props in a
    close visual ring (`near_ring_min_m .. near_ring_max_m`) around existing task objects
    so both head and wrist cameras see nearby clutter while still strictly avoiding
    target overlap and carry corridors.
    """
    (xmin, xmax), (ymin, ymax) = table_bounds_xy
    x0, x1 = xmin + edge_margin_m, xmax - edge_margin_m
    y0, y1 = ymin + edge_margin_m, ymax - edge_margin_m
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"table bounds too narrow after edge margin: {table_bounds_xy}")

    # Build a dense deterministic candidate grid across the visible tabletop
    xs = np.linspace(x0, x1, 21)
    ys = np.linspace(y0, y1, 15)
    grid_candidates: list[np.ndarray] = [np.array([float(x), float(y)]) for x in xs for y in ys]

    seed_int = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed_int)
    rng.shuffle(grid_candidates)

    obj_pts = [(np.asarray(o["centroid_m"][:2], dtype=float), _object_xy_radius(o)) for o in existing_objects]
    hand_pts = [np.asarray(h[:2], dtype=float) for h in hand_positions_xy]
    seg = (np.asarray(corridor_xy[0][:2], dtype=float), np.asarray(corridor_xy[1][:2], dtype=float)) if corridor_xy else None

    def _valid(cand: np.ndarray, chosen_so_far: list[dict[str, Any]], relax: float) -> tuple[bool, float, float]:
        min_od = float("inf")
        for pt, rad in obj_pts:
            d = float(np.linalg.norm(cand - pt))
            min_od = min(min_od, d)
            req = max(0.068, min_obj_clearance_m - relax) + rad * 0.45
            if d < req:
                return False, min_od, float("inf")
        if seg is not None:
            if _point_to_segment_dist_2d(cand, seg[0], seg[1]) < max(0.062, min_corridor_clearance_m - relax):
                return False, min_od, float("inf")
        min_hd = float("inf")
        for hp in hand_pts:
            d = float(np.linalg.norm(cand - hp))
            min_hd = min(min_hd, d)
            if d < max(0.072, min_hand_clearance_m - relax):
                return False, min_od, min_hd
        if any(float(np.linalg.norm(cand - np.array([c["x"], c["y"]]))) < max(0.08, min_prop_spacing_m - relax * 0.5) for c in chosen_so_far):
            return False, min_od, min_hd
        return True, min_od, min_hd

    chosen: list[dict[str, Any]] = []

    # Pass A: near-target visual ring placements (crowds both head & wrist camera FOV!)
    if near_ring_count > 0 and obj_pts:
        near_cands = [
            c for c in grid_candidates
            if near_ring_min_m <= min(float(np.linalg.norm(c - pt)) for pt, _ in obj_pts) <= near_ring_max_m
        ]
        # Prefer closest-in ring points first (with deterministic tie-break via shuffled list)
        near_cands.sort(key=lambda c: min(float(np.linalg.norm(c - pt)) for pt, _ in obj_pts))
        for relax in (0.0, 0.015):
            for cand in near_cands:
                if len(chosen) >= min(count, near_ring_count):
                    break
                ok, min_od, min_hd = _valid(cand, chosen, relax)
                if not ok:
                    continue
                chosen.append(
                    {
                        "x": round(float(cand[0]), 4),
                        "y": round(float(cand[1]), 4),
                        "z": round(float(table_top_z), 5),
                        "yaw_deg": round(rng.uniform(-180.0, 180.0), 1),
                        "min_obj_dist_m": round(min_od, 4) if math.isfinite(min_od) else None,
                        "min_hand_dist_m": round(min_hd, 4) if math.isfinite(min_hd) else None,
                        "zone": "near_ring",
                    }
                )
            if len(chosen) >= min(count, near_ring_count):
                break

    # Pass B: fill remaining count across the visible tabletop
    for relax in (0.0, 0.02):
        for cand in grid_candidates:
            if len(chosen) >= count:
                break
            ok, min_od, min_hd = _valid(cand, chosen, relax)
            if not ok:
                continue
            chosen.append(
                {
                    "x": round(float(cand[0]), 4),
                    "y": round(float(cand[1]), 4),
                    "z": round(float(table_top_z), 5),
                    "yaw_deg": round(rng.uniform(-180.0, 180.0), 1),
                    "min_obj_dist_m": round(min_od, 4) if math.isfinite(min_od) else None,
                    "min_hand_dist_m": round(min_hd, 4) if math.isfinite(min_hd) else None,
                    "zone": "tabletop",
                }
            )
        if len(chosen) >= count:
            break

    if len(chosen) < count:
        raise RuntimeError(
            f"could only place {len(chosen)}/{count} collision-free distractors on table {table_bounds_xy}"
        )
    return chosen


def discover_clutter_assets(
    clutter_root: Path,
    preferred_categories: tuple[str, ...],
    forbidden_categories: tuple[str, ...] = (),
    count: int = 3,
    seed_key: str = "default",
) -> list[tuple[str, Path]]:
    """Deterministically select real non-colliding RoboDojo Clutter .usdz assets."""
    forbidden = {c.lower() for c in forbidden_categories}
    pool: list[tuple[str, Path]] = []
    for cat in preferred_categories:
        if cat.lower() in forbidden:
            continue
        cat_dir = clutter_root / cat
        if not cat_dir.is_dir():
            continue
        usdz_files = sorted(cat_dir.glob("*/*.usdz"))
        if not usdz_files:
            usdz_files = sorted(cat_dir.glob("*.usdz"))
        if usdz_files:
            pool.append((cat, usdz_files[0]))
    if len(pool) < count:
        raise RuntimeError(
            f"insufficient clutter assets under {clutter_root}: found {len(pool)}, need {count}"
        )
    seed_int = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed_int)
    indices = list(range(len(pool)))
    rng.shuffle(indices)
    return [pool[i] for i in indices[:count]]


def _infer_table_bounds_xy(scene_table: dict[str, Any], objects: list[dict[str, Any]]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Derive safe tabletop XY rectangle from scene.table() metadata."""
    # SceneTruthRecorder.table() exposes top_z_m and typically bbox_world_min_m / bbox_world_max_m or position_m + bbox_local
    if "bbox_world_min_m" in scene_table and "bbox_world_max_m" in scene_table:
        lo, hi = scene_table["bbox_world_min_m"], scene_table["bbox_world_max_m"]
        return ((float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1])))
    if "position_m" in scene_table and "bbox_local_min_m" in scene_table and "bbox_local_max_m" in scene_table:
        pos = np.asarray(scene_table["position_m"], dtype=float)
        lo = np.asarray(scene_table["bbox_local_min_m"], dtype=float)
        hi = np.asarray(scene_table["bbox_local_max_m"], dtype=float)
        # Clamp to robot-facing camera-visible front half of tabletop if table is huge
        xmin = max(float(pos[0] + lo[0]), float(pos[0] - 0.45))
        xmax = min(float(pos[0] + hi[0]), float(pos[0] + 0.45))
        ymin = max(float(pos[1] + lo[1]), float(pos[1] - 0.30))
        ymax = min(float(pos[1] + hi[1]), float(pos[1] + 0.25))
        return ((xmin, xmax), (ymin, ymax))
    # Fallback: envelope around existing task objects expanded moderately
    if objects:
        xs = [float(o["centroid_m"][0]) for o in objects]
        ys = [float(o["centroid_m"][1]) for o in objects]
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        return ((cx - 0.40, cx + 0.40), (cy - 0.25, cy + 0.22))
    return ((-0.38, 0.38), (-0.24, 0.22))


class DistractorInjector:
    """Spawn visual-only RoboDojo clutter props under /World/VisualV2Distractors.

    Strictly isolated from /World/envs/env_0 so PhysX contacts, SceneTruthRecorder
    inventories, and ExactSnapshot rigid-body checks experience ZERO change.
    """

    SCOPE_PATH = "/World/VisualV2Distractors"
    CLUTTER_ROOT = Path(os.environ.get("DOJO_BENCH_ROBODOJO_ROOT", "/workspace/RoboDojo")) / "Assets/Object/RoboDojo/Clutter"

    def __init__(self, adapter, scene, spec: dict[str, Any], variant: str = "distractors_clutter"):
        if variant not in VARIANT_SPECS or VARIANT_SPECS[variant]["kind"] != "3d_distractors":
            raise ValueError(f"not a distractor variant: {variant}")
        self.adapter = adapter
        self.scene = scene
        self.spec = spec
        self.variant = variant
        self.vspec = VARIANT_SPECS[variant]
        self._applied = False
        self._meta: dict[str, Any] = {}

    def apply(self) -> dict[str, Any]:
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        import omni.usd

        if self._applied:
            return dict(self._meta)

        errors: list[str] = []
        objects = self.scene.objects(errors)
        if errors:
            raise RuntimeError(f"scene observer error before distractor planning: {errors}")
        table = self.scene.table(errors)
        if errors:
            raise RuntimeError(f"table observer error before distractor planning: {errors}")
        table_top_z = float(table["top_z_m"])
        stage = omni.usd.get_context().get_stage()
        # Prefer exact USD world bounds of the actual Table prim so distractors always land on the visible tabletop
        bounds_xy = None
        table_roots = _find_table_prims(stage, self.adapter)
        if table_roots:
            tb_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            tb_rng = tb_cache.ComputeWorldBound(table_roots[0]).ComputeAlignedRange()
            if not tb_rng.IsEmpty():
                tlo, thi = tb_rng.GetMin(), tb_rng.GetMax()
                # Clamp to central camera-visible tabletop region (avoid far edges & robot base)
                xmin, xmax = float(tlo[0]), float(thi[0])
                ymin, ymax = float(tlo[1]), float(thi[1])
                if xmax - xmin >= 0.40 and ymax - ymin >= 0.30:
                    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
                    bounds_xy = (
                        (max(xmin + 0.04, cx - 0.36), min(xmax - 0.04, cx + 0.36)),
                        (max(ymin + 0.06, cy - 0.24), min(ymax - 0.06, cy + 0.24)),
                    )
        if bounds_xy is None:
            bounds_xy = _infer_table_bounds_xy(table, objects)

        robot = self.scene.robot(self.adapter.state())
        hand_xy = [
            (float(robot["left"]["grasp_center_m"][0]), float(robot["left"]["grasp_center_m"][1])),
            (float(robot["right"]["grasp_center_m"][0]), float(robot["right"]["grasp_center_m"][1])),
        ]

        # Derive approximate carry corridor if target & destination exist
        corridor_xy = None
        if len(objects) >= 2:
            corridor_xy = (
                (float(objects[0]["centroid_m"][0]), float(objects[0]["centroid_m"][1])),
                (float(objects[1]["centroid_m"][0]), float(objects[1]["centroid_m"][1])),
            )

        base_task = self.spec["base_task"]
        forbidden = BASE_TASKS[base_task]["forbidden_clutter"]
        seed_key = f"{base_task}--{self.spec['layout']}--{self.variant}"

        placements = plan_distractor_placements(
            table_bounds_xy=bounds_xy,
            table_top_z=table_top_z,
            existing_objects=objects,
            hand_positions_xy=hand_xy,
            corridor_xy=corridor_xy,
            count=int(self.vspec["count"]),
            near_ring_count=int(self.vspec.get("near_ring_count", 0)),
            near_ring_min_m=float(self.vspec.get("near_ring_min_m", 0.085)),
            near_ring_max_m=float(self.vspec.get("near_ring_max_m", 0.155)),
            min_obj_clearance_m=float(self.vspec["min_obj_clearance_m"]),
            min_corridor_clearance_m=float(self.vspec["min_corridor_clearance_m"]),
            min_hand_clearance_m=float(self.vspec["min_hand_clearance_m"]),
            min_prop_spacing_m=float(self.vspec["min_prop_spacing_m"]),
            edge_margin_m=0.05,
            seed_key=seed_key,
        )
        assets = discover_clutter_assets(
            self.CLUTTER_ROOT,
            preferred_categories=tuple(self.vspec["preferred_categories"]),
            forbidden_categories=forbidden,
            count=len(placements),
            seed_key=seed_key,
        )

        if stage.GetPrimAtPath(self.SCOPE_PATH).IsValid():
            stage.RemovePrim(self.SCOPE_PATH)
        stage.DefinePrim(self.SCOPE_PATH, "Xform")

        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        spawned: list[dict[str, Any]] = []
        max_extent = float(self.vspec.get("target_max_extent_m", 0.095))

        for idx, ((cat, usdz_path), place) in enumerate(zip(assets, placements)):
            prim_path = f"{self.SCOPE_PATH}/distractor_{idx}_{cat}"
            xform = UsdGeom.Xform.Define(stage, prim_path)
            prim = xform.GetPrim()
            prim.GetReferences().AddReference(str(usdz_path))

            # Strip / disable any physics rigid bodies or colliders so PhysX never touches these props
            for sub in Usd.PrimRange(prim):
                if sub.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(sub).GetRigidBodyEnabledAttr().Set(False)
                    sub.RemoveAPI(UsdPhysics.RigidBodyAPI)
                if sub.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(sub).GetCollisionEnabledAttr().Set(False)
                    sub.RemoveAPI(UsdPhysics.CollisionAPI)

            # Compute unscaled local bounding box to normalize scale & place flush on tabletop
            bbox_cache.Clear()
            rng_box = bbox_cache.ComputeLocalBound(prim).ComputeAlignedRange()
            scale = 1.0
            min_z = 0.0
            if not rng_box.IsEmpty():
                lo = rng_box.GetMin()
                hi = rng_box.GetMax()
                dims = [float(hi[i] - lo[i]) for i in range(3)]
                longest = max(dims)
                if longest > 1e-4:
                    if longest > max_extent:
                        scale = max_extent / longest
                    elif longest < 0.04:
                        scale = 0.055 / longest
                min_z = float(lo[2]) * scale

            z_world = float(table_top_z) - min_z + 0.0005
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(float(place["x"]), float(place["y"]), z_world))
            xform.AddRotateZOp().Set(float(place["yaw_deg"]))
            xform.AddScaleOp().Set(Gf.Vec3f(float(scale), float(scale), float(scale)))

            spawned.append(
                {
                    "prim_path": prim_path,
                    "category": cat,
                    "asset": str(usdz_path),
                    "position_m": [float(place["x"]), float(place["y"]), round(z_world, 5)],
                    "yaw_deg": float(place["yaw_deg"]),
                    "scale": round(float(scale), 4),
                    "min_obj_dist_m": place["min_obj_dist_m"],
                    "min_hand_dist_m": place["min_hand_dist_m"],
                }
            )

        self._applied = True
        self._meta = {
            "variant": self.variant,
            "scope_path": self.SCOPE_PATH,
            "table_top_z_m": table_top_z,
            "table_bounds_xy": bounds_xy,
            "spawned": spawned,
        }
        return dict(self._meta)

    def restore(self) -> None:
        if not self._applied:
            return
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if stage.GetPrimAtPath(self.SCOPE_PATH).IsValid():
            stage.RemovePrim(self.SCOPE_PATH)
        self._applied = False


# ---------------------------------------------------------------------------
# Stage 4: Mild Head-Camera Extrinsic / Viewpoint Jitter (Pure Math + USD)
# ---------------------------------------------------------------------------

def compute_jittered_pose_wxyz(
    pos: np.ndarray | list[float],
    quat_wxyz: np.ndarray | list[float],
    translation_m: tuple[float, float, float],
    euler_deg: tuple[float, float, float],
    layout: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically perturb camera position + orientation (wxyz convention).

    Alternates horizontal sign by layout parity so directional biases cancel
    across layouts while staying 100% deterministic per layout.
    """
    p0 = np.asarray(pos, dtype=np.float64).reshape(3)
    q0_wxyz = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q0_wxyz))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError(f"invalid camera quaternion: {quat_wxyz}")
    q0_wxyz = q0_wxyz / norm

    sign = 1.0 if (int(layout) % 2 == 0) else -1.0
    # Only flip lateral X translation and yaw/roll across layouts; keep forward Y and vertical Z
    # non-inverted so the camera never moves backward into its physical mounting bezel.
    dt = np.array([translation_m[0] * sign, translation_m[1], translation_m[2]], dtype=np.float64)
    de = np.array([euler_deg[0], euler_deg[1] * sign, euler_deg[2] * sign], dtype=np.float64)

    p1 = p0 + dt
    r0 = Rotation.from_quat([q0_wxyz[1], q0_wxyz[2], q0_wxyz[3], q0_wxyz[0]])
    r_delta = Rotation.from_euler("xyz", de, degrees=True)
    r1 = r0 * r_delta
    q1_xyzw = r1.as_quat()
    q1_wxyz = np.array([q1_xyzw[3], q1_xyzw[0], q1_xyzw[1], q1_xyzw[2]], dtype=np.float64)
    q1_wxyz /= np.linalg.norm(q1_wxyz)
    return p1, q1_wxyz


def _locate_head_camera(adapter):
    """Find the head camera object in RoboDojo camera_manager (never wrist cameras)."""
    cm = getattr(getattr(adapter, "env", None), "camera_manager", None)
    if cm is None:
        raise RuntimeError("adapter.env.camera_manager not available")
    cams = cm.cameras[0] if isinstance(cm.cameras, (list, tuple)) else cm.cameras.get(0, [])
    items = list(cams.items()) if isinstance(cams, dict) else list(enumerate(cams))
    for key, cam in items:
        pp = str(getattr(cam, "prim_path", "") or "").lower()
        name = str(getattr(cam, "name", "") or "").lower()
        kstr = str(key).lower()
        if any(tok in pp or tok in name or tok in kstr for tok in ("wrist", "left_hand", "right_hand")):
            continue
        if any(tok in pp or tok in name or tok in kstr for tok in ("head", "face", "front", "cam_head")):
            return cam
    # Fallback: if there are 3 cameras and 2 have wrist in path, pick the remaining one
    non_wrist = [
        cam for _, cam in items
        if "wrist" not in str(getattr(cam, "prim_path", "")).lower()
        and "wrist" not in str(getattr(cam, "name", "")).lower()
    ]
    if len(non_wrist) == 1:
        return non_wrist[0]
    raise RuntimeError(
        f"could not uniquely identify cam_head among {[getattr(c, 'prim_path', repr(c)) for _, c in items]}"
    )


def _locate_head_camera_mount(adapter):
    """Find the head camera AND its parent mount Xform (so moving the mount moves
    both the camera sensor and its visual housing together with zero self-occlusion).
    Returns (mount_obj, mode) where mode is 'xform' (SingleGeometryPrim) or 'camera'.
    """
    cam = _locate_head_camera(adapter)
    cam_path = str(getattr(cam, "prim_path", "") or "")
    cm = getattr(getattr(adapter, "env", None), "camera_manager", None)
    xforms_all = getattr(cm, "cameras_xform", None)
    if xforms_all is not None and cam_path:
        xforms = xforms_all[0] if isinstance(xforms_all, (list, tuple)) else xforms_all.get(0, [])
        items = list(xforms.values()) if isinstance(xforms, dict) else list(xforms)
        for xf in items:
            xp = str(getattr(xf, "prim_path", "") or "")
            if xp and (cam_path == xp or cam_path.startswith(xp + "/")):
                return xf, "xform"
    return cam, "camera"


class HeadCameraJitter:
    """Apply small deterministic extrinsic jitter to cam_head mount only, with exact restore."""

    def __init__(self, adapter, variant: str, layout: int = 0):
        if variant not in VARIANT_SPECS or VARIANT_SPECS[variant]["kind"] != "3d_camera_jitter":
            raise ValueError(f"not a camera jitter variant: {variant}")
        self.adapter = adapter
        self.variant = variant
        self.layout = int(layout)
        self.spec = VARIANT_SPECS[variant]
        self._target = None
        self._mode: str = "xform"
        self._orig_pos: np.ndarray | None = None
        self._orig_quat: np.ndarray | None = None
        self._applied = False
        self._meta: dict[str, Any] = {}

    def apply(self) -> dict[str, Any]:
        if self._applied:
            return dict(self._meta)
        target, mode = _locate_head_camera_mount(self.adapter)
        if mode == "xform":
            orig_pos, orig_quat = target.get_local_pose()
        else:
            orig_pos, orig_quat = target.get_local_pose("usd")
        orig_pos_arr = np.asarray(orig_pos, dtype=np.float64).reshape(3).copy()
        orig_quat_arr = np.asarray(orig_quat, dtype=np.float64).reshape(4).copy()

        new_pos, new_quat = compute_jittered_pose_wxyz(
            orig_pos_arr,
            orig_quat_arr,
            translation_m=tuple(self.spec["translation_m"]),
            euler_deg=tuple(self.spec["euler_deg"]),
            layout=self.layout,
        )
        if mode == "xform":
            target.set_local_pose(translation=new_pos, orientation=new_quat)
        else:
            target.set_local_pose(new_pos, new_quat, "usd")

        self._target = target
        self._mode = mode
        self._orig_pos = orig_pos_arr
        self._orig_quat = orig_quat_arr
        self._applied = True
        self._meta = {
            "variant": self.variant,
            "mount_mode": mode,
            "camera_prim_path": str(getattr(target, "prim_path", "")),
            "orig_local_pos_m": [round(float(x), 5) for x in orig_pos_arr],
            "new_local_pos_m": [round(float(x), 5) for x in new_pos],
            "translation_delta_m": [round(float(x), 5) for x in (new_pos - orig_pos_arr)],
            "orig_local_quat_wxyz": [round(float(x), 6) for x in orig_quat_arr],
            "new_local_quat_wxyz": [round(float(x), 6) for x in new_quat],
            "euler_deg_spec": list(self.spec["euler_deg"]),
        }
        return dict(self._meta)

    def restore(self) -> None:
        if not self._applied or self._target is None:
            return
        if self._mode == "xform":
            self._target.set_local_pose(translation=self._orig_pos, orientation=self._orig_quat)
        else:
            self._target.set_local_pose(self._orig_pos, self._orig_quat, "usd")
        self._applied = False


# ---------------------------------------------------------------------------
# Unified Scene Perturbation Context Manager
# ---------------------------------------------------------------------------

class ScenePerturbationContext:
    """Applies any Stage 2/3/4 3D visual perturbation and guarantees clean restore()."""

    def __init__(self, adapter, scene, spec: dict[str, Any], work_dir: Path | None = None):
        self.adapter = adapter
        self.scene = scene
        self.spec = spec
        self.variant = spec["variant"]
        self.work_dir = work_dir
        self._perturber = None
        self.metadata: dict[str, Any] = {}

    def apply(self, render_settle: int = 16) -> dict[str, Any]:
        kind = VARIANT_SPECS[self.variant]["kind"]
        if kind == "3d_table_material":
            self._perturber = TableMaterialPerturber(self.adapter, self.variant, work_dir=self.work_dir)
            self.metadata = self._perturber.apply()
        elif kind == "3d_distractors":
            self._perturber = DistractorInjector(self.adapter, self.scene, self.spec, variant=self.variant)
            self.metadata = self._perturber.apply()
        elif kind == "3d_camera_jitter":
            self._perturber = HeadCameraJitter(self.adapter, self.variant, layout=self.spec["layout"])
            self.metadata = self._perturber.apply()
        else:
            self.metadata = {"variant": self.variant, "scene_3d": False}
            return dict(self.metadata)

        # Render settle frames WITHOUT advancing physics so Hydra flushes visual changes
        env = self.adapter.env
        sim = env.sim.sim
        before = (env.sim._sim_step_counter, float(sim.current_time))
        for _ in range(render_settle):
            env.render()
        after = (env.sim._sim_step_counter, float(sim.current_time))
        if before != after:
            raise RuntimeError(f"3D visual perturbation advanced physics: {before} -> {after}")
        return dict(self.metadata)

    def restore(self, render_settle: int = 24) -> None:
        if self._perturber is None:
            return
        try:
            self._perturber.restore()
        finally:
            self._perturber = None
            env = getattr(self.adapter, "env", None)
            if env is not None:
                for _ in range(render_settle):
                    env.render()

    def __enter__(self) -> "ScenePerturbationContext":
        self.apply()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.restore()


# ---------------------------------------------------------------------------
# Dual-Metric Visual Robustness v2 Scorer
# ---------------------------------------------------------------------------

def score_visual_v2(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Joint Success P(ctrl & pert), Conditional Retention P(pert | ctrl),
    and Stage Completion Ratio Retention across all paired clean/perturbed trials.
    """
    by_group: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in records:
        spec = rec.get("spec", {})
        group = spec.get("group") or f"vis2-{rec.get('base_task', rec.get('task'))}-l{rec.get('layout')}"
        variant = rec.get("variant") or spec.get("variant")
        if not variant:
            continue
        by_group.setdefault(group, {})[variant] = rec

    def _is_scored(r: dict[str, Any]) -> bool:
        return r.get("status") == "scored"

    def _ok(r: dict[str, Any]) -> bool:
        return _is_scored(r) and bool(r.get("success"))

    def _stage_ratio(r: dict[str, Any]) -> float:
        if not _is_scored(r):
            return 0.0
        stages = r.get("stages") or []
        n = len(stages)
        if n <= 0:
            return 1.0 if r.get("success") else 0.0
        return float(r.get("completed", 0)) / float(n)

    pairs: list[dict[str, Any]] = []
    for group, vmap in sorted(by_group.items()):
        ctrl = vmap.get("control")
        if ctrl is None:
            continue
        ctrl_ok = _ok(ctrl)
        ctrl_sr = _stage_ratio(ctrl)
        base_task = ctrl.get("spec", {}).get("base_task") or ctrl.get("base_task") or ctrl.get("task")
        for variant, pert in sorted(vmap.items()):
            if variant == "control":
                continue
            stage_cat = VARIANT_SPECS.get(variant, {}).get("stage", "other")
            pert_ok = _ok(pert)
            pert_sr = _stage_ratio(pert)
            pairs.append(
                {
                    "group": group,
                    "base_task": base_task,
                    "variant": variant,
                    "perturbation_stage": stage_cat,
                    "ctrl_scored": _is_scored(ctrl),
                    "pert_scored": _is_scored(pert),
                    "ctrl_success": ctrl_ok,
                    "pert_success": pert_ok,
                    "joint_success": bool(ctrl_ok and pert_ok),
                    "ctrl_stage_ratio": ctrl_sr,
                    "pert_stage_ratio": pert_sr,
                    "joint_stage_ratio": min(ctrl_sr, pert_sr),
                }
            )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {
                "pairs": 0,
                "ctrl_pass": 0,
                "pert_pass": 0,
                "joint_pass": 0,
                "ctrl_sr_pct": None,
                "pert_sr_pct": None,
                "joint_sr_pct": None,
                "retention_pct": None,
                "stage_joint_pct": None,
                "stage_retention_pct": None,
            }
        ctrl_pass = sum(1 for p in subset if p["ctrl_success"])
        pert_pass = sum(1 for p in subset if p["pert_success"])
        joint_pass = sum(1 for p in subset if p["joint_success"])
        stage_joint = 100.0 * sum(p["joint_stage_ratio"] for p in subset) / n
        ctrl_stage_sum = sum(p["ctrl_stage_ratio"] for p in subset)
        pert_given_ctrl_stage = sum(min(p["ctrl_stage_ratio"], p["pert_stage_ratio"]) for p in subset)
        return {
            "pairs": n,
            "ctrl_pass": ctrl_pass,
            "pert_pass": pert_pass,
            "joint_pass": joint_pass,
            "ctrl_sr_pct": round(100.0 * ctrl_pass / n, 2),
            "pert_sr_pct": round(100.0 * pert_pass / n, 2),
            "joint_sr_pct": round(100.0 * joint_pass / n, 2),
            "retention_pct": round(100.0 * joint_pass / ctrl_pass, 2) if ctrl_pass > 0 else None,
            "stage_joint_pct": round(stage_joint, 2),
            "stage_retention_pct": round(100.0 * pert_given_ctrl_stage / ctrl_stage_sum, 2)
            if ctrl_stage_sum > 1e-9
            else None,
        }

    by_stage = {
        st: _agg([p for p in pairs if p["perturbation_stage"] == st])
        for st in STAGES_ORDER
        if any(p["perturbation_stage"] == st for p in pairs)
    }
    by_variant = {
        v: _agg([p for p in pairs if p["variant"] == v])
        for v in sorted({p["variant"] for p in pairs})
    }
    by_task = {
        t: _agg([p for p in pairs if p["base_task"] == t])
        for t in sorted({p["base_task"] for p in pairs})
    }
    # Balanced macro average across present perturbation stages (equal weight per stage!)
    stage_joints = [m["joint_sr_pct"] for m in by_stage.values() if m["joint_sr_pct"] is not None]
    stage_rets = [m["retention_pct"] for m in by_stage.values() if m["retention_pct"] is not None]
    return {
        "overall": _agg(pairs),
        "macro_by_stage": {
            "stages": list(by_stage.keys()),
            "joint_sr_pct": round(sum(stage_joints) / len(stage_joints), 2) if stage_joints else None,
            "retention_pct": round(sum(stage_rets) / len(stage_rets), 2) if stage_rets else None,
        },
        "by_stage": by_stage,
        "by_variant": by_variant,
        "by_task": by_task,
    }
