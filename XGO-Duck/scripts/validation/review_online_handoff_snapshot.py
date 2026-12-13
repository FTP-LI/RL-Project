"""Check the control-330 checkpoint and quantify drift after restoring the same state twice."""
import csv,json
import numpy as np
from review_online_second_dwell import ROOT,table,verified,read
STAGE="online-handoff-snapshot"
OUT=ROOT/"records/reports"/STAGE

def main():
    node=read(ROOT/"project.json")["goal_execution"]["online_handoff_snapshot"]
    path=verified(ROOT/node["collection"],node["collection_sha256"])
    c=read(path)
    cfg=read(verified(ROOT/node["protocol"],node["protocol_sha256"]))
    assert c["learning_updates"]==0 and cfg["environment"]["seed"]==1257
    proof=read(verified(path.parent/"handoff.json",c["handoff_sha256"]))
    cases=sorted(set(proof["worlds"])|{176,316,672,677,863})
    groups={w:name for name,ids in cfg["seven_command"]["groups"].items() for w in ids}
    raw=[]
    for role in ("selected-first","selected-repeat"):
        folder=path.parent/role
        b=c["branches"][role]
        assert c["early_restore"][role]==dict(physical=proof["proof"],planner=proof["memory"])
        assert proof["proof"]["physical"]["counters"]==[330,1650]
        a={}
        for part in b["chunks"]:
            if part["last"]<=330:continue
            with np.load(verified(folder/part["file"],part["sha256"])) as z:
                ids=z["control"]>330
                for k in ("control","qpos","angular_velocity","height","original_feet","active","joint_envelope_ok","mode","roll_phase","head_contact"):
                    a.setdefault(k,[]).append(z[k][ids])
        a={k:np.concatenate(v) for k,v in a.items()}
        np.testing.assert_array_equal(a["control"],np.arange(331,601))
        with np.load(verified(folder/"pre-roll-standing.npz",b["standing_sha256"])) as z:
            a["target"]=z["actual_target"][230:500]
            a["obs"]=z["actor_input"][230:500]
        a["tilt"]=np.degrees(np.arccos((1-2*(a["qpos"][:,:,4:6].astype(float)**2).sum(2)).clip(-1,1)))
        a["speed"]=np.linalg.norm(a["angular_velocity"],axis=2)
        a["stable"]=(a["tilt"]<=15)&(a["speed"]<=1)&(abs(a["height"]-.139158)<=.02)&a["original_feet"].all(-1)&a["active"]&a["joint_envelope_ok"]
        a["hold"]=a["stable"][70:220].all(0)
        a["roll"]=(a["mode"][-1]==1)&(a["roll_phase"][-1]==1)
        a["logs"]=read(verified(folder/"pivot-journal/dwell-events.json",b["dwell-events.json"]))
        raw.append(a)
    a,b=raw
    target=abs(a["target"]-b["target"]).max(axis=2)
    observed=abs(a["obs"]-b["obs"]).max(axis=2)
    angle=abs(a["qpos"][:,:,7:]-b["qpos"][:,:,7:]).max(axis=2)
    assert np.isfinite(target).all() and np.isfinite(angle).all()
    def first(x,k):
        ids=np.flatnonzero(x)
        return int(k+ids[0]) if len(ids) else None
    def different(x):return np.flatnonzero(a[x]^b[x]).tolist()
    def agree(x):return int((a[x]&b[x]).sum())
    def report(x):return [int(r[x].sum()) for r in raw]
    result=dict(physical=proof["proof"]["physical"]["state_sha256"],planner=proof["memory"],coverage=proof["worlds"],
        initial_target_delta=float(target[0].max()),initial_obs_delta=float(observed[0].max()),
        first_target_delta_above_1e_5=first((target>1e-5).any(1),330),first_joint_delta_above_1e_5=first((angle>1e-5).any(1),331),
        hold150=report("hold"),both_hold=agree("hold"),hold_disagree=different("hold"),
        roll=report("roll"),both_roll=agree("roll"),roll_disagree=different("roll"))
    summary=[];trace=[]
    for w in cases:
        def handoff(r):return next((e["control"] for e in r["logs"].get(str(w),[]) if e["entry"]),None)
        summary.append(dict(world=w,command=groups[w],planned=int(w in proof["worlds"]),entry_a=handoff(a),entry_b=handoff(b),
            first_target_drift=first(target[:,w]>1e-5,330),first_joint_drift=first(angle[:,w]>1e-5,331),
            hold_a=int(a["hold"][w]),hold_b=int(b["hold"][w]),roll_a=int(a["roll"][w]),roll_b=int(b["roll"][w])))
        for i in range(min(220,len(target))):
            trace.append(dict(world=w,command_step=330+i,state_step=331+i,peak_target_delta_rad=target[i,w],
                peak_joint_delta_rad=angle[i,w],tilt_a_deg=a["tilt"][i,w],tilt_b_deg=b["tilt"][i,w],
                speed_a=a["speed"][i,w],speed_b=b["speed"][i,w],both_feet_a=int(a["original_feet"][i,w].all()),both_feet_b=int(b["original_feet"][i,w].all())))
    table(OUT/"paired.csv",summary)
    table(OUT/"trace.csv",trace)
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2))
    print(result)
    print((OUT/"paired.csv").read_text())
if __name__=="__main__":main()
