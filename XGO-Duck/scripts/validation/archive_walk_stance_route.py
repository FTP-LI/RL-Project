"""Keep full 42.5 s recordings, eligibility and fresh interval scores separate from the same-state study."""
from analyze_walk_speed_tracking import ROOT,OUT,ROLES,NAMES,read,digest,dump,table
import shutil
import numpy as np
import csv
import sys

def admission(cfg,ledger,role,kind):
    branch=ledger["branches"][role]
    cmd=set(branch.get("command_entry_worlds") or [])
    folder=ROOT/cfg["record"]/role
    if branch["controls"]<600 or not branch.get("command_admission"):
        return []
    item=next(a for a in branch["chunks"] if a["last"]==600)
    src=folder/item["file"]
    assert digest(src)==item["sha256"]
    with np.load(src) as z:
        roll=set(np.flatnonzero((z["mode"][-1]==1)&(z["roll_phase"][-1]==1)).tolist())
    assert cmd<=roll
    result=[]
    for name,ids in cfg["seven_command"]["groups"].items():
        assigned=set(ids)
        before=assigned-roll
        after=(assigned&roll)-cmd
        assert len(assigned&cmd)==branch["command_admission"][name]
        result.append(dict(source=kind,role=role,command=name,assigned=len(ids),roll_entry=len(assigned&roll),
                    admitted=len(assigned&cmd),before_roll=len(before),after_roll=len(after),
                    before_ids=" ".join(map(str,sorted(before))),after_ids=" ".join(map(str,sorted(after)))))
    return result

def main(stage):
    independent=stage.endswith("independent")
    node=read(ROOT/"project.json")["goal_execution"][stage.replace("-","_")]
    folder=ROOT/"records/reports"/stage
    for name in ("result","collection","protocol"):
        assert digest(ROOT/node[name])==node[name+"_sha256"]
    cfg=read(ROOT/node["protocol"]);plan=cfg["seven_command"]
    ledger=read(ROOT/node["collection"]);base=ROOT/cfg["record"]
    scores=read(ROOT/node["result"])
    assert not ledger["hardware_io"] and not ledger["learning_updates"] and ledger["actor_weights_unchanged"]
    assert ledger["actual_slide_friction"]==.8 and ledger["resets"]==1
    refs=read(OUT.parent/"online-standing-transfer/analysis.json")["results"]
    with (OUT/"phases.csv").open() as f:bench=list(csv.DictReader(f))
    from analyze_walk_speed_tracking import sources
    if not independent:
        old,prev=sources()
        assert old["seven_command"]==plan and cfg["models"]==old["models"]
    checkpoints=[];worldspeeds=[]
    rows=[];summary=[];postures=[];clocks=[];videos={}
    runs={"independent":scores["result"]} if independent else scores["results"]
    for role,run in runs.items():
        branch=ledger["branches"][role]
        checkpoints.extend(admission(cfg,ledger,role,"trial"))
        if not independent:checkpoints.extend(admission(old,prev,role,"original"))
        for basis in ("requested","actual"):
            for pose,x in run["getup"][basis].items():
                postures.append(dict(role=role,basis=basis,pose=pose,timely=x["timely_holds"],total=x["episodes"],passed=x["passed"]))
        length=branch["controls"]
        assert length==run["controls"]
        source=base/role/"clip-step-0.mp4";vid=run["video"]
        assert digest(source)==vid["sha256"]
        shutil.copyfile(source,folder/(role+".mp4"))
        videos[role]=dict(sha256=digest(folder/(role+".mp4")),frames=vid["frames"],seconds=length*.02,command=vid["camera_command"])
        summary.append(dict(role=role,controls=length,pre_roll_standing=run["pre_roll_standing"],roll_complete=run["roll_complete"],complete=run["complete"],passed=run["passed_development_gate"]))
        if length==2125:
            arrays=[]
            for chunk in branch["chunks"]:
                if chunk["last"]<=1125:continue
                src=base/role/chunk["file"];assert digest(src)==chunk["sha256"]
                with np.load(src) as z:
                    keep=z["control"]>1125
                    arrays.append([z[key][keep] for key in ("control","mode","velocity")])
            control,mode,speed=map(np.concatenate,zip(*arrays))
            np.testing.assert_array_equal(control,np.arange(1126,2126))
        for name,ids in plan["groups"].items():
            row=dict(role=role,command=name,assigned=len(ids),admitted=run["command_admission"][name] if run["command_admission"] else None,baseline_complete=refs[role]["commands"][name]["complete"] if not independent else None,complete=None,functional=None,speed=None,yaw=None,slip=None,full_mae=None,steady_mae=None,baseline_full_mae=None,baseline_steady_mae=None)
            if length==2125:
                c=run["commands"][name];stat=c["original_command_score"]
                row.update(complete=c["complete"],functional=stat["functional_development_pass"],speed=stat["signed_speed"],yaw=stat["yaw_error"],slip=stat["contact_slip"])
                if name in NAMES:
                    keep=np.array(ids)[mode[0,ids]==2];axis=int(name!="forward");req=plan["commands"][name][axis]
                    a=speed[:,keep,axis].astype(float).T.reshape(len(keep),20,50).mean(2)*np.sign(req)
                    assert len(keep)==row["admitted"]
                    if stat["survivors"]==len(keep):assert abs(a.mean()-row["speed"])<1e-5
                    for world,series in zip(keep,a):
                        worldspeeds.append(dict(role=role,command=name,world=int(world),**{f"s{i+1:02}":v for i,v in enumerate(series)}))
                    err=abs(a-abs(req))
                    row.update(full_mae=float(err.mean()),steady_mae=float(err[:,5:].mean()))
                    if not independent:
                        b=next(v for v in bench if v["command"]==name and v["role"]==role)
                        row.update(baseline_full_mae=float(b["block_mae"]),baseline_steady_mae=float(b["steady_mae"]))
                    for i,v in enumerate(a.mean(0)):clocks.append(dict(role=role,command=name,second=i+1,speed=v))
            rows.append(row)
    table(folder/"commands.csv",rows);table(folder/"postures.csv",postures);table(folder/"overview.csv",summary)
    if checkpoints:table(folder/"admission.csv",checkpoints)
    if worldspeeds:table(folder/"worlds.csv",worldspeeds)
    dump(folder/"inputs.json",{role:dict(forward=ledger.get("forward_input_readback",{}).get(role,[]),
                   lateral_amplitude=branch.get("lateral_input_magnitude")) for role,branch in ledger["branches"].items()})
    if clocks:table(folder/"seconds.csv",clocks)
    dump(folder/"video-check.json",videos)
    if not independent:
        verdict=read(folder/"joint-decision.json")
        target=cfg["speed_trial"]["passed"]
        required=[n for n in NAMES if ("forward-0135" if n=="forward" else "lateral-028") in target]
        accuracy=all(row["full_mae"] is not None and row["full_mae"]<row["baseline_full_mae"] and row["steady_mae"]<row["baseline_steady_mae"] for row in rows if row["command"] in required)
        proof=dict(configuration=target,passed_both=verdict["both_passed"],retained=verdict["retained"],improved=accuracy,
                   low_friction_pass=verdict["route_passed"] and accuracy,nominal_friction_pending=True,independent_allowed=False,learning_updates=0,hardware_io=False,seed=1257)
        proof["accuracy_by_role"]={}
        for role in runs:
            values=[x for x in rows if x["role"]==role and x["command"] in required]
            tested=all(x["full_mae"] is not None for x in values)
            proof["accuracy_by_role"][role]=dict(measured=tested,improved=all(
                x["full_mae"]<x["baseline_full_mae"] and x["steady_mae"]<x["baseline_steady_mae"]
                for x in values) if tested else None)
        proof["improved_definition"]="All directions and both error windows measured and improved on BOTH development repeats"
        dump(folder/"qualification.json",proof)
        print(proof)
    print(summary)
if __name__=="__main__":main(sys.argv[1] if len(sys.argv)>1 else "walk-stance-route")
