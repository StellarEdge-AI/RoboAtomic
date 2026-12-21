"""Audit expansion rollouts and generate the comparison asset alongside the v1 report."""
import argparse
import base64
from collections import Counter, defaultdict
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import re
import shutil
from types import ModuleType, SimpleNamespace

import av
import numpy as np
from PIL import Image

from extended import expansion_dual, expansion_exact, expansion_long, expansion_recovery, expansion_visual
from extended.report import (CAMERAS, MAX_THUMB_MAE, THUMB_SIZE, check, sha, verified_action_sequence,
                             verified_video, verify_digests)
from spatial.protocol import MODELS
from scoring.placement import TASKS as PLACEMENT_TASKS, placement_episode


MODULES = {"long": expansion_long, "visual": expansion_visual, "dual": expansion_dual}
REPO = Path(__file__).resolve().parents[1]
INITIAL_PROTOCOL = {
    "long": "6003307f1ee487eb577e7bcc0afe20a91cf9412076d6677ab7aa9165f49b8af7",
    "visual": "db3c7cbdaf8b556d18b2a763d3f38556d3728e2b881ae30332090c3c4c4ba448",
    "dual": "29b43fa857dc4685ff7e7fe6160c861af71ab3e4de49861bed9354c2923c4f70",
}
SETTLED_PROTOCOL = {
    "long": "74bf2cd75f33814571f361b71af4b49a2897a2224fb9cc50c74f1f3e714755dc",
    "visual": "6b6c7a0a434eac85c1b14c423828b16377d6659a5b15b970ed6d207e9c17caa8",
    "dual": "8b87048490773c4d94f11b51b6b6ddefe461b2832ca548f1a046423ede09dccd",
}
SETTLED_HELPER = "b4de65e5f2bed7408850a81f1033d506e5b2f6892ad44a9d574a627138afd4fa"
EXACT_PROTOCOL = {
    "long": "941f184c9341b4bd86bba32ad4bbed001f41d3edec01503ce103c70134dc10dd",
    "visual": "9193d61e69cbed601dccba9bb4640aef74936de23a75fdd75bbcac522f1ba89c",
    "dual": "a4cbcfbde97ccd8dd06482e2c95857fe8f51de2e7da726f9f81f7b9076ddfe1c",
}
EXACT_HELPER = "4dd2219370241e1838d1718b763b8ffb30e90d4d7c9c47d52407063b457f7292"
DIGIT_PROTOCOL = "461551b8735c09d2a2fdf7cbc79c1e88dddb5ca5cca51c492af86138ca5292a8"
DIGIT_SCORER = "07f8168a70334965abfd5228d73ee9f5175b4b88308036a9646d472fdb6adbe1"
RESTORE_LIMITS = dict(joint_pos=.005, joint_vel=.05, joint_pos_target=1e-6, joint_vel_target=1e-6,
                      joint_effort_target=1e-6, position=.004, linear_velocity=.02, angular_velocity=.1,
                      angle_deg=3.)
STAGE_LABELS = {"approach":"接近目标","push":"向轮廓推动","align_and_withdraw":"对齐后撤手",
                "lift":"抓取并提起","stack_and_release":"堆叠并释放","carry_toward_bank":"向存钱罐运送",
                "above_bin":"移至桶口","drop_inside":"投入桶内","place_and_release":"放至目标并释放",
                "tap":"敲击","rebound":"敲击后抬起"}


def read(path):
    def reject(x):
        raise ValueError(f"invalid JSON number {x}")
    return json.loads(path.read_bytes(), parse_constant=reject)


def sources(root, family):
    names = ["extended/expansion_"+family+".py", "extended/visual_batch.py", "extended/worker.py",
             "extended/expansion_batch.py", "spatial/native.py"]
    files = sorted((root/n for n in names), key=lambda f: f.name)
    if not all(f.is_file() for f in files):
        return None
    return sha(b"".join(f.name.encode()+b"\0"+f.read_bytes() for f in files))


def frozen_modules(root, family, trusted, manifest):
    """Only compile a historical scorer when its entire five-file bundle matches reviewed bytes."""
    allowed = {INITIAL_PROTOCOL[family],SETTLED_PROTOCOL[family],EXACT_PROTOCOL[family]} | {sources(t, family) for t in trusted}
    if family=="long":
        allowed.add(DIGIT_PROTOCOL)
    registry = {}
    for archive in sorted(root.glob("src*")):
        digest = sources(archive, family)
        if digest is None or digest not in allowed:
            continue
        scorer = archive/"extended"/("expansion_"+family+".py")
        check(sha(scorer.read_bytes()) == manifest["files"][scorer.relative_to(root).as_posix()]["sha256"],
              "archived scoring module differs from synchronization manifest")
        for name in ("spatial/fixtures.py", "spatial/protocol.py"):
            check(sha((archive/name).read_bytes()) in {sha((t/name).read_bytes()) for t in trusted if (t/name).is_file()},
                  "unreviewed contact or checkpoint source")
        if digest in (SETTLED_PROTOCOL[family],EXACT_PROTOCOL[family],DIGIT_PROTOCOL):
            helper=archive/"extended/expansion_recovery.py"
            check(sha(helper.read_bytes())==sha(Path(expansion_recovery.__file__).read_bytes())==SETTLED_HELPER,
                  "unreviewed settling helper")
        if digest in (EXACT_PROTOCOL[family],DIGIT_PROTOCOL):
            helper=archive/"extended/expansion_exact.py"
            check(sha(helper.read_bytes())==sha(Path(expansion_exact.__file__).read_bytes())==EXACT_HELPER,
                  "unreviewed exact readback helper")
        if digest==DIGIT_PROTOCOL:
            check(family=="long" and sha(scorer.read_bytes())==DIGIT_SCORER,"unreviewed digit semantics")
        module = ModuleType("frozen_"+family+"_"+digest)
        exec(compile(scorer.read_bytes(), str(scorer), "exec"), module.__dict__)
        registry[digest] = module
    return registry


def thumbnail(x):
    return np.asarray(Image.fromarray(x).resize(THUMB_SIZE, Image.Resampling.BOX), dtype=np.float32)


def decode_thumbs(encoded):
    check(set(encoded)==CAMERAS, "missing raw camera views")
    result = {}
    for camera, data in encoded.items():
        with Image.open(BytesIO(base64.b64decode(data, validate=True))) as img:
            check(img.format=="PNG" and img.mode=="RGB" and img.size==THUMB_SIZE, "invalid raw thumbnail")
            result[camera] = np.asarray(img, dtype=np.float32)
    return result


def mae(a, b):
    return float(np.abs(a.astype(np.float32)-b.astype(np.float32)).mean())


def bounded(data,limits,reason):
    check(set(data)==set(limits) and all(0<=data[k]<=v for k,v in limits.items()),reason)


def exact_preparation(info, snapshot):
    prep=info["preparation"]
    check(prep==snapshot["preparation"] and prep["version"]=="exact-native-rigid-v1" and
          prep["source_sha256"]==EXACT_HELPER and prep["physics_steps_before_snapshot"]==240 and
          prep["observed_tail_steps"]==24 and prep["native_actions"]==0 and prep["contact_prime_steps"]==12 and
          prep["render_refresh_after_write"]==48,"unverified exact-state acquisition")
    limits={k:RESTORE_LIMITS[k] for k in ("position","angle_deg")}
    bounded(prep["tail_max_pose_delta"],limits,"unstable initial rigid pose window")
    bounded(prep["preflight_restore_delta"],RESTORE_LIMITS,"incomplete exact restore preflight")
    for delta in (prep["readback"],info["exact_readback"]):
        bounded(delta["prime_displacement"],limits,"contact priming displacement exceeded measured bounds")
        bounded(delta["saved_to_rendered_delta"],RESTORE_LIMITS,"rendered native readback exceeded measured bounds")
    saved,rendered=prep["measured_initial_rigid"],snapshot["physics"]["rigid"]
    check(bool(saved) and set(saved)==set(rendered),"native rigid inventory mismatch")
    for name,body in saved.items():
        actual=rendered[name]
        for kind in ("position","angular_velocity","linear_velocity"):
            a,b=(np.asarray(row[kind],dtype=float) for row in (body,actual))
            check(a.shape==b.shape==(3,) and np.isfinite(a).all() and np.isfinite(b).all() and
                  np.linalg.norm(a-b)<=RESTORE_LIMITS[kind],"saved and rendered rigid pose/twist mismatch: "+name)
        check(expansion_exact._pose_delta(body,actual)[1]<=limits["angle_deg"],"saved and rendered orientation differs")


def premodel_failure(records, expected):
    if expansion_recovery.eligible(records,expected):
        return True
    keys=[(r["case_id"],r["model"]) for r in records]
    # Bootstrap instability has no frames or checkpoint session and is recorded
    # by the native stability checker before the adapter constructor returns.
    return (bool(expected) and len(keys)==len(set(keys)) and set(keys)==set(expected) and
            all(r["status"]=="preparation_error" and not r["forwards"] and not r["frames"] and
                not r.get("partial_video_sha256") and not r.get("video_sha256") and
                "UnStableError" in r.get("error","") and "check_layout_stability" in r.get("traceback","")
                for r in records))


def fixed_scene(record, snapshot):
    info = record["fixed_scene"]
    check(snapshot["scene_id"]==info["scene_id"] and snapshot["sha256"]==info["snapshot_sha256"] and
          re.fullmatch("[a-f0-9]{32}",info["scene_id"]) and re.fullmatch("[a-f0-9]{64}",info["snapshot_sha256"]),
          "shared physics snapshot does not match the case")
    metrics = info["physics_max_delta"]
    check(metrics.keys()==RESTORE_LIMITS.keys() and all(0<=metrics[k]<=v for k,v in RESTORE_LIMITS.items()),
          "native restoration error exceeds its bound")
    if record["source_sha256"]==SETTLED_PROTOCOL[record["family"]]:
        prep=info["preparation"]
        check(prep==snapshot["preparation"] and prep["version"]=="settled-rigid-v1" and
              prep["source_sha256"]==SETTLED_HELPER and prep["physics_steps_before_snapshot"]==120 and
              prep["observed_tail_steps"]==12 and prep["native_actions"]==0,"unverified settled-scene acquisition")
        delta=prep["preflight_restore_delta"]
        check(delta.keys()==RESTORE_LIMITS.keys() and all(0<=delta[k]<=v for k,v in RESTORE_LIMITS.items()),
              "settled double-restore exceeded its bounds")
        peaks=prep["maximum_native_twist"]
        check(set(peaks)==set(snapshot["physics"]["rigid"]) and all(set(p)=={"linear","angular"} and
              all(np.isfinite(x) and x>=0 for x in p.values()) for p in peaks.values()),"unverified settling tail")
    elif record["source_sha256"] in (EXACT_PROTOCOL[record["family"]],DIGIT_PROTOCOL):
        exact_preparation(info,snapshot)
    refs, raw = decode_thumbs(snapshot["reference"]), decode_thumbs(info["raw_thumbnails"])
    check(set(info["raw_thumbnail_mae"])==CAMERAS, "missing RGB restoration metrics")
    for camera in CAMERAS:
        measured=mae(raw[camera],refs[camera])
        check(measured<=MAX_THUMB_MAE and abs(measured-info["raw_thumbnail_mae"][camera])<1e-4,
              "raw camera restoration differs from snapshot")
    return raw


def prompts_for(spec, record, module):
    family, frames = record["family"], record["frames"]
    if family=="visual":
        return [module.Hover.prompt(SimpleNamespace(task=spec["task"],side=frames[0]["arm"]))]
    if family=="dual":
        return [module.task_prompt(spec["task"],i) for i in range(len(record["stages"]))]
    # Every actually delegated long-chain stage must have a consistent hierarchical prompt.
    # Case source and stage verification bind the atom text generator and selected object.
    by_stage={}
    for call in record["forwards"]:
        prompt, index = call["prompt"], call["stage"]
        lines = prompt.splitlines()
        check(len(lines)==3 and all(line.startswith(k) and line.removeprefix(k).strip()
              for line,k in zip(lines,("Global Task: ","Sub Task: ","Atom Task: "))),"invalid long stage instruction")
        check(by_stage.setdefault(index,prompt)==prompt, "long-chain stage prompt changed")
    check(len({p.splitlines()[0] for p in by_stage.values()})==1, "long-chain global instruction changed")
    return [by_stage[i] for i in range(len(by_stage))]


def bindings(first):
    return {k:first[k] for k in ("arm","target","target_instance","target_category","destination",
            "destination_instance","destination_category","target_ids","target_id","inventory") if k in first}


def digit_prompts(record,snapshot,module,layout):
    first=record["frames"][0]
    digits={}
    for inst in snapshot["physics"]["rigid"]:
        match=re.fullmatch(r"number_(\d+)_(\d+)",inst)
        if match:digits[inst]=int(match[1])%10
    check(len(digits)>=2,"missing measured digit inventory")
    target=first["target_instance"]
    highest=max(digits.values())
    check(first["target_category"]=="number" and digits.get(target)==highest and list(digits.values()).count(highest)==1,
          "target is not the unique highest displayed digit")
    check(first["destination_category"]=="cube_cushion" and
          re.fullmatch(r"cube_cushion_\d+_\d+",first["destination_instance"]) and
          re.fullmatch(r"mat_\d+",first["destination"]),"invalid native square mat binding")
    check(re.fullmatch(r"[a-f0-9]{64}",layout["sha256"]),"invalid native layout provenance")
    numbers=[o for o in layout["objects"] if o["category"]=="number"]
    ranking={o["label"]:int(o["category_idx"])%10 for o in numbers}
    check(len(ranking)==len(numbers) and sorted(ranking.values())==sorted(digits.values()) and
          ranking.get(first["target"])==highest,"digit label and measured native instances disagree")
    mats=sorted((o for o in layout["objects"] if o["category"]=="cube_cushion"),key=lambda o:o["default_pos"][0])
    check(len(mats)>=2 and len({m["label"] for m in mats})==len(mats) and
          all(len(m["default_pos"])==3 and np.isfinite(m["default_pos"]).all() for m in mats) and
          mats[1]["default_pos"][0]-mats[0]["default_pos"][0]>=.002 and
          mats[0]["label"]==first["destination"],"selected destination is not the leftmost native mat")
    names=(f"the digit {highest}","the leftmost square mat")
    case=SimpleNamespace(task="arrange_largest_number",names=names,arm=first["arm"],stage=0)
    prompts=[]
    for i in range(len(record["stages"])):
        case.stage=i
        prompts.append(module.Chain.prompt(case))
    return prompts


def audit(spec, record, module, snapshot, movie, digit_layout=None):
    frames,steps = record["frames"],record["steps"]
    check(type(steps) is int and 0<steps<=module.HORIZON and
          [f["step"] for f in frames]==list(range(steps+1)), "incomplete native interval")
    outcome=module.verify(spec,record)
    check(type(record["success"]) is bool and type(record["completed"]) is int and
          record["success"]==outcome["success"] and record["completed"]==outcome["completed"],
          "score replay disagrees with published outcome")
    if record["family"]=="long":
        check(list(module.RECIPES[spec["task"]][2])==record["stages"],"long-chain stage catalog mismatch")
        if spec["task"] in PLACEMENT_TASKS:
            outcome["placement_diagnostics"] = placement_episode(record)
        last_change = record["changes"][-1]["step"] if record["changes"] else 0
        stop = "success" if record["success"] else ("stage_budget" if steps-last_change>=64 else "horizon")
        check(record["stop"]==stop and (record["success"] or steps-last_change==64 or steps==module.HORIZON),
              "incomplete long-chain stage budget")
    elif record["family"]=="visual":
        expected_events = [dict(step=steps,stage=1)] if outcome["success"] else []
        check(record["stages"]==["hover"] and record["changes"]==expected_events, "visual stage events mismatch")
    prompts=prompts_for(spec,record,module)
    if record["source_sha256"]==DIGIT_PROTOCOL:
        check(spec["task"]=="arrange_largest_number","digit protocol used on unrelated task")
        check(digit_layout is not None,"missing native digit/mat layout")
        semantic=digit_prompts(record,snapshot,module,digit_layout)
        check(prompts==semantic[:len(prompts)],"predicted digit/mat instructions do not match native target")
    verified_action_sequence(record,prompts,record["changes"])
    verify_digests(record["raw_rgb"])
    if record["family"]=="visual":
        check(record["original_rgb"]==record["raw_rgb"],"visual source frame hashes disagree")
    if record["family"]!="visual" or spec["variant"]=="control":
        check(record["forwards"][0]["rgb"]==record["raw_rgb"], "unmodified model input changed")
    thumbs=fixed_scene(record,snapshot)
    first=verified_video(movie,steps+1,record["video_sha256"],first_rgb=True)
    raw_head=thumbs["cam_head"].astype(np.uint8)
    if spec.get("variant")=="grayscale":
        raw_head=module.transform({"head":raw_head},"grayscale")["head"]
    # The quarter-resolution image is still twice the width and height of the raw
    # thumbnail. Validate at thumbnail scale here, and against full-resolution
    # recorded controls on the same snapshot in the cross-condition comparison.
    check(mae(thumbnail(first),raw_head)<=MAX_THUMB_MAE,"recorded head camera differs from the raw input")
    outcome.update(steps=steps,stages=record["stages"],stage_events=record["changes"],
                   stage_prompts=prompts,video_sha256=record["video_sha256"],status="scored",
                   source_sha256=record["source_sha256"],scene_id=snapshot["scene_id"],
                   snapshot_sha256=snapshot["sha256"])
    pose=np.asarray(frames[0]["pair_pose"],dtype=float).reshape(-1,3)
    check(len(pose)>=2 and np.isfinite(pose).all(),"invalid handoff coordinates")
    diagnostics=dict(raw=thumbs,pose=pose,bindings=bindings(frames[0]),first=first,module=module)
    return outcome,diagnostics


def pair_error(items):
    for (a,x),(b,y) in combinations(items,2):
        if any(a[k]!=b[k] for k in ("scene_id","snapshot_sha256","source_sha256")):
            return "模型或条件的场景快照、执行协议不一致"
        if x["bindings"]!=y["bindings"] or a["stage_prompts"][0]!=b["stage_prompts"][0]:
            return "目标、手臂角色或初始指令不一致"
        if x["pose"].shape!=y["pose"].shape or np.linalg.norm(x["pose"]-y["pose"],axis=1).max()>.004:
            return "初始手爪或物体位置相差超过 4 mm"
        if max(mae(x["raw"][k],y["raw"][k]) for k in CAMERAS)>MAX_THUMB_MAE:
            return "原始三路相机首帧偏差超过 8 / 255"
    return None


def publish_clip(source, dest, digest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists() or sha(dest.read_bytes())!=digest:
        temp=dest.with_suffix(".incoming")
        shutil.copyfile(source,temp)
        check(sha(temp.read_bytes())==digest,"changed camera recording during copy")
        temp.replace(dest)
    return "media/"+dest.parent.name+"/"+dest.name


def partial(record, movie, dest):
    """Keep a prefix recording when its hash, native frame count and model proofs agree."""
    digest=record.get("partial_video_sha256")
    if not digest or not movie.is_file() or not record.get("forwards"):
        return {}
    frames=record["frames"]
    check([f["step"] for f in frames]==list(range(len(frames))),"partial native interval gap")
    calls=record["forwards"]
    for call in calls:
        check(call["proof"]==dict(checkpoint=MODELS[record["model"]],commit="ca15093",
              seed=42+call["step"],task_block_sha256=sha(call["prompt"].encode())),"partial checkpoint proof mismatch")
    # A rejected camera observation is logged by the state observer before
    # the RGB check and is never written to the encoder or sent to the model.
    recorded_frames=len(frames)-(record.get("error")=="ValueError('invalid native RGB')")
    check(recorded_frames>0 and all(call["step"]<recorded_frames for call in calls),
          "checkpoint evidence exceeds the recorded camera prefix")
    verified_video(movie,recorded_frames,digest)
    return dict(src=publish_clip(movie,dest,digest),steps=recorded_frames-1,video_sha256=digest,
                summary="提前结束的已录制轨迹",partial=True)


def metric(rows,label,predicate):
    return dict(label=label,unit="rate",n=len(rows),
                **{m:sum(predicate(row["models"][m]) for row in rows) for m in MODELS})


def visual_pairs(rows, diagnostics,anchors=()):
    by_group=defaultdict(dict)
    anchor_by_group={a["group"]:a for a in anchors}
    for row in rows:
        by_group[row["group"]][row["variant"]]=row
    contrasts,excluded=[],[]
    for variants in by_group.values():
        for variant,changed in variants.items():
            if variant=="control":
                continue
            control=variants.get("control")
            if changed.get("origin")=="supplemental" and changed["group"] in anchor_by_group:
                control=anchor_by_group[changed["group"]]
            reason="缺少可比的原图对照"
            if control:
                keys=(control["key"],changed["key"])
                reason=pair_error([diagnostics[k][m] for k in keys for m in MODELS])
                if not reason:
                    for m in MODELS:
                        _,c=diagnostics[keys[0]][m]
                        _,d=diagnostics[keys[1]][m]
                        expected=d["module"].transform({"head":c["first"]},variant)["head"]
                        if mae(thumbnail(expected),thumbnail(d["first"]))>MAX_THUMB_MAE:
                            reason="原图的指定变换与实际回放首帧偏差超过 8 / 255"
                            break
            info=dict(task=changed["task"],layout=changed["layout"],group=changed["group"],
                      variant=variant,changed_key=changed["key"],control_key=control["key"] if control else None,
                      control_origin=control.get("origin","primary") if control else None,
                      changed_origin=changed.get("origin","primary"))
            if reason:
                excluded.append(dict(**info,reason=reason))
            else:
                contrasts.append(info)
    return contrasts,excluded


def missing_before_action(records):
    return bool(records) and all(r["status"]=="preparation_error" and not r["forwards"] and
              not any(f["step"]>0 for f in r["frames"]) and not r.get("video_sha256") and
              not r.get("partial_video_sha256") and
              ("restore mismatch:" in r.get("error","") or "raw observation does not match shared scene:" in r.get("error","") or
               "UnStableError" in r.get("error","") or "native stability" in r.get("error","").lower())
              for r in records)


def supplementation_plan(primary,manifest,supplemental,supp_manifest):
    """Reconstruct the pre-launch selection from immutable original model records."""
    if not supplemental:
        return {}
    path=supplemental/"source-manifest.json"
    check(sha(path.read_bytes())==supp_manifest["files"][path.name]["sha256"],"unverified supplemental selection manifest")
    declaration=read(path)
    check(declaration["primary"]==manifest["run_root"] and declaration["intent"],"supplemental run refers to another primary")
    selected={}
    for cohort in declaration["cohorts"]:
        family,task,layout=(cohort[k] for k in ("family","task","layout"))
        ids={s["id"] for s in MODULES[family].CASES if (s["task"],s["layout"])==(task,layout)}
        check(ids and set(cohort["members"])==ids,"supplemental cohort omits case conditions")
        recovered=set()
        any_scored=False
        for case,members in cohort["members"].items():
            check(set(members)==set(MODELS),"supplemental gate omits a model")
            can_replace=False
            has_execution_error=False
            for model,history in members.items():
                stem=case+"--"+model
                expected=manifest["cases"][stem]["attempts"]
                loaded=[]
                seen=set()
                for row in history["records"]:
                    file=Path(row["path"])
                    check(re.fullmatch(r"runs[\w-]*",file.parts[0]) and
                          tuple(file.parts[1:])==(stem,"result.json"),"undeclared prior evidence location")
                    lane=file.parts[0]
                    prior_path=primary/stem/"attempts"/lane/"result.json"
                    check(lane not in seen and row["sha256"]==expected[lane]["sha256"]==sha(prior_path.read_bytes()),
                          "supplemental eligibility history differs from original")
                    seen.add(lane)
                    record=read(prior_path)
                    check((record["family"],record["task"],record["layout"],record["case_id"],record["model"])==
                          (family,task,layout,case,model),"wrong prior evidence binding")
                    loaded.append(record)
                check(seen==set(expected),"supplemental gate missed primary attempts")
                statuses=[r["status"] for r in loaded]
                check(Counter(statuses)==Counter(history["status"]) and
                      all(s in ("preparation_error","scored","execution_error") for s in statuses),
                      "supplemental primary outcomes differ from gate")
                missing=missing_before_action(loaded)
                check(history["missing_before_policy"]==missing,"supplemental eligibility flag does not match primary evidence")
                can_replace |= missing
                has_execution_error |= "execution_error" in statuses
                any_scored |= "scored" in statuses
            if can_replace and not has_execution_error:
                recovered.add(case)
        check(any_scored and bool(recovered) and recovered==set(cohort["targets"]),
              "supplemental cohort is not a bounded missing-pair completion")
        check(not (ids & selected.keys()),"duplicate supplemental cohort")
        selected.update({key:("target" if key in recovered else "anchor") for key in ids})
    return selected


def case_evidence(root,media,manifest,registry,checked_recoveries,family,specs,spec,supplemental=False,asset_archive=None):
    key=spec["id"]
    variants={}
    entry=dict(family=family,key=key,label=spec["label"]+" · 布局 "+str(spec["layout"]),
               task=spec["task"],layout=spec["layout"],variant=spec.get("variant",spec["task"]),
               group=spec["group"],filterLabel=spec["task"],models={})
    for model in MODELS:
        folder=root/(key+"--"+model)
        status="missing"
        info={}
        try:
            if (folder/"result.json").is_file():
                index=manifest["cases"][folder.name]
                result_path=folder/"result.json"
                record=read(result_path)
                check(index["sha256"]==sha(result_path.read_bytes()) and index["status"]==record["status"],
                      "canonical case differs from synchronized evidence")
                check(record["spec"]==spec and (record["family"],record["case_id"],record["task"],record["layout"],record["model"])
                      ==(family,key,spec["task"],spec["layout"],model),"case specification does not match")
                status=record["status"]
                module=registry.get(record["source_sha256"])
                check(module is not None and spec in module.CASES,"unverified frozen case source")
                lane=index["selected"]
                chosen_protocol=record["source_sha256"]
                if supplemental:
                    check(lane=="runs" and chosen_protocol in (EXACT_PROTOCOL[family],DIGIT_PROTOCOL),"wrong supplemental source or attempt lane")
                elif chosen_protocol in (SETTLED_PROTOCOL[family],EXACT_PROTOCOL[family],DIGIT_PROTOCOL):
                    cohort=(spec["task"],spec["layout"],chosen_protocol)
                    if cohort not in checked_recoveries:
                        expected=[(s["id"],m) for s in specs if (s["task"],s["layout"])==cohort[:2] for m in MODELS]
                        stages=[("runs",INITIAL_PROTOCOL[family])]
                        digit_repair=chosen_protocol==DIGIT_PROTOCOL
                        if digit_repair:
                            check(family=="long" and spec["task"]=="arrange_largest_number" and lane=="runs-digits",
                                  "digit repair outside intended task/lane")
                            for optional,source in (("runs-settled",SETTLED_PROTOCOL[family]),("runs-exact",EXACT_PROTOCOL[family])):
                                if any(optional in manifest["cases"][i+"--"+m]["attempts"] for i,m in expected):
                                    stages.append((optional,source))
                        elif chosen_protocol==EXACT_PROTOCOL[family]:
                            stages.append(("runs-settled",SETTLED_PROTOCOL[family]))
                        binding_failure=False
                        for prior_lane,prior_source in stages:
                            prior_rows=[]
                            for i,m in expected:
                                stem=i+"--"+m
                                result_path=root/stem/"attempts"/prior_lane/"result.json"
                                check(sha(result_path.read_bytes())==manifest["cases"][stem]["attempts"][prior_lane]["sha256"],
                                      "superseded attempt differs from sync manifest")
                                prior_record=read(result_path)
                                check(prior_record["source_sha256"]==prior_source and
                                      (prior_record["family"],prior_record["task"],prior_record["layout"])==(family,*cohort[:2]),
                                      "superseded attempt has wrong task or source")
                                prior_rows.append(prior_record)
                            if digit_repair:
                                check({(r["case_id"],r["model"]) for r in prior_rows}==set(expected) and all(
                                    r["status"]=="preparation_error" and not r["forwards"] and
                                    not any(f["step"]>0 for f in r["frames"]) and not r.get("partial_video_sha256") and
                                    not r.get("video_sha256") for r in prior_rows),"digit repair supersedes a model action")
                                binding_failure|=any(r.get("error")=="ValueError('invalid digit model or ambiguous mat order')"
                                                     for r in prior_rows)
                            else:
                                check(premodel_failure(prior_rows,expected),"superseded cohort was not a pre-model preparation failure")
                        if digit_repair:
                            check(binding_failure,"no observed native digit binding failure in prior cohort")
                        checked_recoveries.add(cohort)
                attempt=folder/"attempts"/lane
                dest=media/(folder.name+("-paired" if supplemental else "")+".mp4")
                if status=="scored":
                    snap_file=root/lane/("snapshot-"+family+"-"+spec["task"]+"-"+str(spec["layout"])+".json")
                    check(sha(snap_file.read_bytes())==manifest["files"][snap_file.relative_to(root).as_posix()]["sha256"],
                          "snapshot differs from synchronization manifest")
                    digit_layout=None
                    if chosen_protocol==DIGIT_PROTOCOL:
                        asset_root,asset_manifest=asset_archive or (root,manifest)
                        path=asset_root/"worker-artifacts.json"
                        check(sha(path.read_bytes())==asset_manifest["files"][path.name]["sha256"],
                              "native task asset references differ from synchronized source")
                        data=read(path)
                        check(re.fullmatch("[a-f0-9]{64}",data["native_sha256"]) and
                              Path(data["source"]).name=="arrange_largest_number.py","unknown native digit task source")
                        digit_layout=data["layouts"][str(spec["layout"])]
                    model_data,diag=audit(spec,record,module,read(snap_file),attempt/"head.mp4",digit_layout)
                    model_data["src"]=publish_clip(attempt/"head.mp4",dest,record["video_sha256"])
                    model_data["result_sha256"]=index["sha256"]
                    info=model_data
                    variants[model]=(info,diag)
                else:
                    check(status in ("preparation_error","execution_error"),"unknown trial status")
                    info["error"]=record.get("error","")[:350]
                    if status=="execution_error":
                        # Recording may end between two successful observations. Preserve
                        # the execution error even when its partial movie is unusable.
                        try:
                            info.update(partial(record,attempt/"head.mp4",dest))
                        except (ValueError,OSError,KeyError,IndexError,TypeError,av.FFmpegError) as err:
                            info["video_error"]=str(err)
        except (ValueError,OSError,KeyError,IndexError,TypeError,av.FFmpegError) as exc:
            status="invalid_evidence"
            info={"error":str(exc)}
        entry["models"][model]=dict(info,status=status)
    reason=pair_error(list(variants.values())) if len(variants)==2 else "一侧或两侧缺少完整可评分轨迹"
    return entry,variants,reason


def build(base,root,media,trusted=(),supplemental=None):
    previous=read(base)
    check(previous["checkpoints"]==MODELS,"base checkpoint catalog mismatch")
    manifest=read(root/"sync-index.json")
    check(not manifest["problems"],"unresolved evidence conflicts")
    supp_manifest=read(supplemental/"sync-index.json") if supplemental else None
    check(not supp_manifest or not supp_manifest["problems"],"unresolved supplemental evidence conflicts")
    selected=supplementation_plan(root,manifest,supplemental,supp_manifest)
    output=dict(version=1,checkpoints=MODELS,base_sha256=sha(base.read_bytes()),families={})
    if supplemental:
        output["supplemental_selection_sha256"]=sha((supplemental/"source-manifest.json").read_bytes())
    for family,local in MODULES.items():
        specs=local.CASES
        check(len({s["id"] for s in specs})==len(specs),"duplicate case identifiers")
        prior=previous["families"][family]
        check(prior["planned"]+len(specs)==50,"expected fifty cases per dimension")
        registry=frozen_modules(root,family,[REPO,*trusted],manifest)
        supp_registry=frozen_modules(supplemental,family,[REPO,*trusted],supp_manifest) if supplemental else {}
        checked_recoveries=set()
        counts={m:Counter() for m in MODELS}
        primary_counts={m:Counter() for m in MODELS}
        supp_counts={m:Counter() for m in MODELS}
        anchors=[]
        rows,excluded=[],[]
        diagnostics={}
        for spec in specs:
            key=spec["id"]
            entry,variants,reason=case_evidence(root,media,manifest,registry,checked_recoveries,family,specs,spec)
            for model in MODELS:
                primary_counts[model][entry["models"][model]["status"]]+=1
            if key in selected:
                alternate,peers,why=case_evidence(supplemental,media,supp_manifest,supp_registry,set(),
                                                   family,specs,spec,supplemental=True,asset_archive=(root,manifest))
                for model in MODELS:
                    supp_counts[model][alternate["models"][model]["status"]]+=1
                if selected[key]=="target":
                    check(reason and not any(v["status"]=="execution_error" for v in entry["models"].values()) and
                          any(v["status"]=="preparation_error" for v in entry["models"].values()),
                          "supplemental pair cannot replace this case")
                    primary_detail=dict(models=entry["models"],reason=reason)
                    alternate_detail=dict(models=alternate["models"],reason=why)
                    if not why:
                        entry,variants,reason=alternate,peers,None
                        entry["origin"]="supplemental"
                    entry.update(primary=primary_detail,supplemental=alternate_detail)
                elif family=="visual" and spec["variant"]=="control" and not why:
                    alternate.update(key="supplemental:"+key,case_id=key,origin="supplemental_anchor")
                    anchors.append(alternate)
                    diagnostics[alternate["key"]]=peers
            for model in MODELS:
                counts[model][entry["models"][model]["status"]]+=1
            if reason:
                excluded.append(dict(entry,reason=reason))
            else:
                rows.append(entry)
                if family=="visual":
                    diagnostics[key]=variants
        groups=[]
        for task in dict.fromkeys(s["task"] for s in specs):
            task_cases=[s for s in specs if s["task"]==task]
            eligible=[r for r in rows if r["task"]==task]
            metrics=[metric(eligible,"完成测试目标",lambda m:m["success"])]
            if family=="long":
                for i,name in enumerate(local.RECIPES[task][2],1):
                    metrics.append(metric(eligible,STAGE_LABELS.get(name,name),lambda m,index=i:m["completed"]>=index))
            groups.append(dict(task=task,label=task_cases[0]["label"].split(" · ")[0],planned=len(task_cases),
                               paired=len(eligible),metrics=metrics))
        data=dict(planned=50,base_planned=prior["planned"],extra_planned=len(specs),
                  paired=prior["paired"]+len(rows),base_paired=prior["paired"],extra_paired=len(rows),
                  cases=specs,rows=rows,excluded=excluded,coverage=counts,groups=groups,
                  primary_coverage=primary_counts,supplemental_coverage=supp_counts,supplemental_anchors=anchors,
                  metrics=[metric(rows,"新增用例完成目标",lambda m:m["success"])])
        if family=="visual":
            data["visual_contrasts"],data["contrast_excluded"]=visual_pairs(rows,diagnostics,anchors)
            data["contrast_metrics"]=[]
            for variant,label in local.LABELS.items():
                if variant=="control":
                    continue
                matches=[c for c in data["visual_contrasts"] if c["variant"]==variant]
                for name,predicate in (("原图达标",lambda c,d:c),("变换后达标",lambda c,d:d),
                                       ("原图达标、变换后失去",lambda c,d:c and not d),
                                       ("原图未达标、变换后新增",lambda c,d:d and not c)):
                    counts_by_model={}
                    for model in MODELS:
                        counts_by_model[model]=sum(predicate(diagnostics[c["control_key"]][model][0]["success"],
                                                   diagnostics[c["changed_key"]][model][0]["success"]) for c in matches)
                    data["contrast_metrics"].append(dict(label=label+" · "+name,unit="rate",n=len(matches),
                                                          **counts_by_model))
        output["families"][family]=data
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("base","evidence","media-dir","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--trusted-source",type=Path,action="append",default=[],
                        help="Additional locally reviewed code root containing extended/ and spatial/.")
    parser.add_argument("--supplemental-evidence",type=Path,help="Independent, predeclared missing-pair run.")
    args=parser.parse_args()
    data=build(args.base,args.evidence,args.media_dir,args.trusted_source,args.supplemental_evidence)
    temp=args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(args.out)
    print({f:dict(paired=d["paired"],coverage=d["coverage"]) for f,d in data["families"].items()})
