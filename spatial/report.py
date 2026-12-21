"""Aggregate completed spatial workers for a Cloudflare Pages deployment."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from math import dist
from pathlib import Path
from statistics import median

from spatial.protocol import CASES, MODELS, design


def read(path):
    return json.loads(path.read_bytes())


def aggregate(roots):
    plan={c["key"]:c for c in design()}
    rows={}
    for root in roots:
        faults=read(root/"render-faults.json") if (root/"render-faults.json").exists() else {}
        for f in root.glob("*/*/result.json"):
            d=read(f)
            case=d["case"]
            key=case["key"]
            model=d["model"]
            first_fault=faults.get(case["item"]+"/"+case["object"])
            if first_fault is not None and f.stat().st_mtime>=first_fault and d["status"]=="scored":
                d["status"]="technical_error"
            if plan.get(key)!=case or model not in MODELS:
                raise ValueError("unknown case: "+str(f))
            old=rows.get((model,key))
            if old and old["status"]==d["status"]=="scored":
                raise ValueError("duplicate scored case: "+str(f))
            d["mtime"]=f.stat().st_mtime
            if old and (old["status"]=="scored" or (d["status"]!="scored" and old["mtime"]>=d["mtime"])):
                continue
            if d["status"]=="scored":
                traj=read(f.with_name("trajectory.json"))
                fw=traj["forwards"]
                if len(traj["frames"])!=65 or [r["step"] for r in fw]!=[0,24,48]:
                    raise ValueError("incomplete policy evidence: "+str(f))
                for r in fw:
                    if r["proof"]["checkpoint"]!=MODELS[model] or r["proof"]["seed"]!=42+r["step"]:
                        raise ValueError("policy acknowledgment mismatch")
                d["proof"]=fw[0]["proof"]["task_block_sha256"]
                d["start_state"]=fw[0]["state"]
                end=traj["frames"][-1]
                d["diagnostics"]=dict(released_supported=end["detached"] and end["supported"],
                    tilted=end["tilt_deg"]>7.5 or end["yaw_error_deg"]>10,
                    held=end["held"],contacted_interface=end.get("engaged",False))
                if case["item"]=="3.4":
                    fitted=[-row["z_mm"] for row in traj["frames"][1:] if row["region"] and row["tilt_deg"]<=7.5 and
                            (row.get("blade_margin_mm",-1)>=0 if case["object"]=="charger" else row["envelope_mm"]<=14.912)]
                    d["metrics"]["max_aligned_depth_mm"]=max([0.,*fitted])
            rows[model,key]=d
    items={}
    for item in CASES:
        keys=[k for k,c in plan.items() if c["item"]==item]
        outcomes={m:dict(Counter(rows.get((m,k),{}).get("status","not_started") for k in keys)) for m in MODELS}
        pairs=[]
        rejected=0
        for key in keys:
            pair=[rows.get((m,key),{}) for m in MODELS]
            if not all(d.get("status")=="scored" for d in pair):
                continue
            a,b=pair
            position=lambda d:[d["start"][k] for k in ("x_mm","y_mm","z_mm")]
            pose_match=all(dist(a["start_state"][s+"_ee_pose"][:3],b["start_state"][s+"_ee_pose"][:3])<=.004
                           for s in ("left","right"))
            if (a["proof"]!=b["proof"] or dist(a["goal"],b["goal"])>.004 or dist(position(a),position(b))>4
                or any(abs(a["start"][k]-b["start"][k])>3 for k in ("tilt_deg","yaw_error_deg")) or not pose_match):
                rejected+=1
                continue
            pairs.append(pair)
        metrics=[]
        for field,label in [("terminal","最后连续 8 步达到目标"),("ever","过程中连续 8 步达到目标")]:
            if pairs:
                metrics.append(dict(label=label,unit="rate",n=len(pairs),
                                    **{m:sum(p[i]["metrics"][field] for p in pairs) for i,m in enumerate(MODELS)}))
        for field,label,unit in [("xy_mm","末态水平误差中位数","mm"),("height_mm","末态高度误差中位数","mm"),
                                 ("tilt_deg","末态倾角误差中位数","deg"),("yaw_deg","末态平面朝向误差中位数","deg")]:
            eligible=[p for p in pairs if field!="yaw_deg" or p[0]["case"]["object"] in ("dustpan","block","figurine","charger")]
            if eligible and (item!="3.2" or unit=="mm"):
                metrics.append(dict(label=label,unit=unit,n=len(eligible),
                                    **{m:median(p[i]["metrics"]["final"][field] for p in eligible)
                                       for i,m in enumerate(MODELS)}))
        if item=="3.1":
            for name,predicate in [
                ("末帧已松手且接触指定支撑",lambda d:d["released_supported"]),
                ("末帧已松手获支撑但放歪",lambda d:d["released_supported"] and d["tilted"])]:
                if pairs:
                    metrics.append(dict(label=name,unit="rate",n=len(pairs),
                        **{m:sum(predicate(p[i]["diagnostics"]) for p in pairs) for i,m in enumerate(MODELS)}))
            tails=[p for p in pairs if all(d["metrics"]["after_support"] is not None for d in p)]
            def angled(err):
                return err["tilt_deg"]>7.5 or err["yaw_deg"]>10
            if tails:
                metrics.append(dict(label="首次支撑时角度达标，8 步后超差",unit="rate",n=len(tails),
                    **{m:sum(not angled(p[i]["metrics"]["first_support"]) and angled(p[i]["metrics"]["after_support"])
                             for p in tails) for i,m in enumerate(MODELS)}))
            for field,label in [("before_release","松手前"),("first_support","首次获得支撑"),("after_support","支撑后第 8 步")]:
                both=[p for p in pairs if all(d["metrics"][field] is not None for d in p)]
                if both:
                    for quantity,name,unit in [("xy_mm","水平误差","mm"),("tilt_deg","倾角误差","deg")]:
                        metrics.append(dict(label=label+name+"中位数",unit=unit,n=len(both),
                            **{m:median(p[i]["metrics"][field][quantity] for p in both) for i,m in enumerate(MODELS)}))
        if item=="3.2" and pairs:
            metrics.append(dict(label="至少一步进入停止容差",unit="rate",n=len(pairs),
                **{m:sum(p[i]["metrics"]["first_entry"] is not None for p in pairs) for i,m in enumerate(MODELS)}))
        if item=="3.4" and pairs:
            for field,label in [("max_depth_mm","相对入口平面的最大下探距离中位数（含孔外）"),
                                ("max_aligned_depth_mm","截面进入插槽时的最大深度中位数")]:
                metrics.append(dict(label=label,unit="mm",n=len(pairs),
                    **{m:median(p[i]["metrics"][field] for p in pairs) for i,m in enumerate(MODELS)}))
        names=dict(pen_holder="笔筒",dustpan="簸箕",bowl="碗",block="长方块",figurine="摆件",tube="试管",charger="充电器")
        if len(CASES[item])>1:
            for obj in CASES[item]:
                subset=[p for p in pairs if p[0]["case"]["object"]==obj]
                if subset:
                    metrics.append(dict(label=names[obj]+"末段达标",unit="rate",n=len(subset),
                        **{m:sum(p[i]["metrics"]["terminal"] for p in subset) for i,m in enumerate(MODELS)}))
        detail=[dict(object=p[0]["case"]["object"],layout=p[0]["case"]["layout"],level=p[0]["case"]["level"],
                     **{m:p[i]["metrics"] for i,m in enumerate(MODELS)}) for p in pairs]
        complete=all(counts.get("not_started",0)==0 for counts in outcomes.values())
        coverage=[]
        for obj in CASES[item]:
            objkeys=[k for k in keys if plan[k]["object"]==obj]
            coverage.append(dict(object=obj,planned=len(objkeys),
                paired=sum(p[0]["case"]["object"]==obj for p in pairs),
                **{m:dict(Counter(rows.get((m,k),{}).get("status","not_started") for k in objkeys)) for m in MODELS}))
        status="全部设置已配对" if len(pairs)==len(keys) else (
            "全部设置已有执行记录" if complete else "部分完成" if pairs else "尚无配对成绩")
        items[item]=dict(planned=len(keys),paired=len(pairs),outcomes=outcomes,metrics=metrics,paired_cases=detail,
                         object_coverage=coverage,
                         status=status,
                         note=f"交接状态超出配对容差的设置有 {rejected} 个。" if rejected else "")
    return dict(version=1,updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),items=items)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots",nargs="+",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(aggregate(args.roots),ensure_ascii=False,indent=2)+"\n",encoding="utf8")
