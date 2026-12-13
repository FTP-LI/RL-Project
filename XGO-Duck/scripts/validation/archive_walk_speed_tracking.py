"""Publish compact matched scores. Raw GPU resumes and full state traces stay on the workstation."""
from analyze_walk_speed_tracking import ROOT,EXP,RAW,OUT,CFG,ROLES,NAMES,read,dump,table,sources,digest
import csv,numpy as np

def rows(p):
    with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    cfg=read(CFG);plan,ledger=sources()
    assert digest(OUT/"phases.csv")==cfg["diagnosis_sha256"]
    archived=read(ROOT/"records/reports/online-standing-transfer/analysis.json")["results"]
    extra=CFG.with_name("walk_speed_lateral.json")
    if extra.exists():
        addon=read(extra);assert addon["earlier_protocol_sha256"]==digest(CFG)
        cfg["arms"].update(addon["arms"])
    forward=CFG.with_name("walk_speed_forward.json")
    if forward.exists():
        item=read(forward);assert item["earlier_protocol_sha256"]==digest(CFG)
        cfg["arms"].update(item["arms"])
    arms=list(cfg["arms"]);pair=[];scores=[];packets=[];poses=[];seconds=[];worlds=[];outcomes=[];snapshots={};all_results={}
    for role in ROLES:
        origin=RAW/role;entry=read(origin/"entry/entry-file.json")
        assert entry["source"]==ledger["branches"][role]["full_snapshot_sha256"]
        assert entry["sha256"]==digest(origin/"entry/command-entry.pt")
        snapshots[role]={key:entry[key] for key in ("source","sha256","admission","roll_complete","eligible")}
        post=read(origin/"entry/postures.json")
        for basis in ("requested","actual"):
            for pose,row in post[basis].items():
                orig=archived[role]["getup"][basis][pose]
                assert (row["episodes"],row["timely_holds"])==(orig["episodes"],orig["timely_holds"])
                poses.append(dict(role=role,basis=basis,pose=pose,total=row["episodes"],timely=row["timely_holds"],passed=row["passed"]))
        active=np.load(origin/"entry/boundary.npz")["eligible"]
        byarm={}
        for arm in arms:
            folder=origin/arm;data=read(folder/"result.json")
            assert data["snapshot_sha256"]==entry["sha256"]
            assert read(folder/"receipt.json")["settings"]==cfg["arms"][arm]
            byarm[arm]=data;obs=rows(folder/"speeds.csv");worlds+=obs
            for name,z in data["commands"].items():
                cs=z["original_command_score"]
                assert z["entered"]==entry["admission"][name]
                scores.append(dict(role=role,arm=arm,command=name,assigned=z["assigned"],entered=z["entered"],complete=z["complete"],route_complete=data["complete"],route_pass=data["passed"],
                    speed=cs["signed_speed"],steady=z.get("steady",""),full_mae=z.get("full_mae",""),steady_mae=z.get("steady_mae",""),first_s=z.get("first_s",""),input_final=z.get("input_final",""),
                    block_error=cs["block_error"],yaw_error=cs["yaw_error"],slip=cs["contact_slip"],posture_bad_fraction=cs["posture_bad_fraction"],survivors=cs["survivors"],successes=cs["successes"],functional=cs["functional_development_pass"]))
                for ep in cs["episode_scores"]:
                    w=ep["world"]
                    outcomes.append(dict(role=role,arm=arm,command=name,world=w,eligible=int(active[w]),success=int(ep["success"]),complete=int(w in data["worlds"]),failed_checks="|".join(ep["failed_checks"])))
                if name not in NAMES:continue
                sub=[r for r in obs if r["command"]==name]
                for i in range(1,21):
                    seconds.append(dict(role=role,arm=arm,command=name,second=i,mean=np.mean([float(r[f"s{i:02}"]) for r in sub])))
            for name,evt in data["delivery"].items():packets.append(dict(role=role,arm=arm,command=name,**evt))
        all_results[role]={arm:dict(complete=v['complete'],passed=v['passed']) for arm,v in byarm.items()}
        for arm,names in [(k,NAMES[:1] if k.startswith("forward-") else NAMES[1:]) for k in arms[2:]]:
            cand=byarm[arm]
            for ref in arms[:2]:
                original=byarm[ref]
                before=set(original['worlds']);after=set(cand['worlds'])
                keep=all(z["complete"]>=original["commands"][n]["complete"] and z["original_command_score"]["functional_development_pass"] for n,z in cand['commands'].items())
                for name in names:
                    aa,bb=original["commands"][name],cand["commands"][name]
                    assert [v["world"] for v in aa["original_command_score"]["episode_scores"]]==[v["world"] for v in bb["original_command_score"]["episode_scores"]]
                    gain=aa["steady_mae"]-bb["steady_mae"];full=aa["full_mae"]-bb["full_mae"]
                    pair.append(dict(role=role,arm=arm,reference=ref,command=name,steady_improvement=gain,full_improvement=full,
                        gained=len(after-before),lost=len(before-after),keep_groups=keep,accuracy=gain>0 and full>0,whole_route=cand["passed"]))
    progress=[]
    for line in (EXP/"run.log").read_text().splitlines():
        if not line.startswith("SPEED "):continue
        _,role,arm,k,last,t,mem,gpu=line.split()
        progress.append(dict(role=role,arm=arm,control=k,end=last,elapsed_seconds=t,gpu_memory_mib=mem,gpu_percent=gpu))
    for filename,data in zip(("postures","matched","delivery","matched-worlds","matched-seconds","paired","outcomes","progress"),(poses,scores,packets,worlds,seconds,pair,outcomes,progress)):
        table(OUT/(filename+".csv"),data)
    decision={}
    for arm in arms[2:]:
        rec=[v for v in pair if v['arm']==arm]
        test=all(v["accuracy"] and v["keep_groups"] for v in rec)
        decision[arm]=dict(paired_pass=test,both_routes_passed=all(v["whole_route"] for v in rec),eligible_for_full_recheck=test)
    dump(OUT/"decision.json",dict(seed=1257,forward_extension_sha256=digest(forward) if forward.exists() else None,protocol_sha256=digest(CFG),lateral_extension_sha256=digest(extra) if extra.exists() else None,source_sha256=cfg["original_collection_sha256"],snapshots=snapshots,results=all_results,decision=decision,
        hardware_io=False,learning_updates=0,holdout_used=False))
    print(decision)
if __name__=="__main__":main()
