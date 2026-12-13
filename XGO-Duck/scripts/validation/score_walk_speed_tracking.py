"""Score a matched command fork with the archived seven-command scorer, retaining absolute entry XY."""
from analyze_walk_speed_tracking import ROOT,RAW,OUT,CFG,ROLES,NAMES,read,dump,sources,digest,table
from verify_nominal_skill_composition import score_commands
import numpy as np
import sys

def load(folder,keys):
    receipt=read(folder/"receipt.json");pieces=[]
    for step in range(1225,2126,100):
        path=folder/f"trace-{step}.npz"
        assert digest(path)==receipt["files"][path.name]
        with np.load(path) as z:pieces.append({k:z[k] for k in keys})
    return {k:np.concatenate([r[k] for r in pieces]) for k in keys}

def audit(plan,ledger,role,arm):
    src=RAW/role;folder=src/arm
    entry=read(src/"entry/entry-file.json")
    receipt=read(folder/"receipt.json")
    assert entry["sha256"]==receipt["snapshot_sha256"] and receipt["steps"]==1000
    d=load(folder,("qpos","mode","height","quaternion","velocity","angular_velocity","foot_positions","foot_speed","original_feet","terminated","actor_axes","actual_target"))
    with np.load(src/"entry/boundary.npz") as start:
        eligible=start["eligible"];ready=start["ready"];initial=start["qpos"]
    np.testing.assert_array_equal(d["mode"][0]==2,ready)
    # The original scorer indexes start - 1 for accumulated displacement; no padding is used in any scored frame.
    part=dict(plan,composition=dict(plan["composition"],command_entry_control=1))
    padded={k:np.concatenate([initial[None] if k=="qpos" else v[:1],v]) for k,v in d.items() if k not in ("actor_axes","actual_target")}
    padded["joint_positions"]=padded["qpos"][...,ledger["qpos_joint_addresses"]]
    results,complete=score_commands(part,padded,padded,eligible,folder)
    report=dict(role=role,arm=arm,snapshot_sha256=entry["sha256"],commands=results,complete=int(complete.sum()),worlds=np.flatnonzero(complete).tolist(),
        admitted=int(ready.sum()),eligible=int(eligible.sum()),roll_complete=entry["roll_complete"])
    report["passed"]=bool(read(src/"entry/postures.json")["functional_coverage_gate"] and entry["roll_complete"]>=812 and complete.sum()>=852 and
        all(row["complete"]>=122 and row["original_command_score"]["functional_development_pass"] for row in results.values()))
    rows=[]
    for n in NAMES:
        assigned=np.array(plan["seven_command"]["groups"][n]);ids=assigned[ready[assigned]]
        axis=int(n!="forward")
        req=plan["seven_command"]["commands"][n][axis]
        v=d["velocity"][:,ids,axis].astype(float).T*np.sign(req)
        x=d["actor_axes"][:,ids,axis]*np.sign(req)
        b=v.reshape(len(ids),20,50).mean(2)
        expected=receipt["settings"].get("absolute_y_input",.24)
        if axis==1:np.testing.assert_allclose(x,expected,rtol=0,atol=1e-6)
        else:
            plateau=receipt["settings"].get("internal_input_m_s",.115)
            np.testing.assert_allclose(x[215:],1.4*plateau,rtol=0,atol=1e-6)
            np.testing.assert_allclose(x[25:201],.21,rtol=0,atol=1e-6)
        score=results[n]["original_command_score"]
        if score["survivors"]==len(ids):assert abs(score["signed_speed"]-b.mean())<1e-5
        for w,values in zip(ids,b):
            rows.append(dict(role=role,arm=arm,command=n,world=w,eligible=int(eligible[w]),complete=int(complete[w]),**{f"s{i+1:02}":a for i,a in enumerate(values)}))
        results[n].update(full_mae=float(abs(b-abs(req)).mean()),steady_mae=float(abs(b[:,5:]-abs(req)).mean()),steady=float(b[:,5:].mean()),first_s=float(b[:,0].mean()),input_final=float(x[-1].mean()))
    table(folder/"speeds.csv",rows)
    target_groups=("forward",) if arm.startswith("forward-") else NAMES[1:] if arm.startswith("lateral-") else ()
    changes={}
    if target_groups:
        k=1326 if arm.startswith("forward-") else 1125
        with np.load(folder/f"readback-{k}.npz") as b,np.load(src/"original-a"/f"readback-{k}.npz") as a:
            for group in target_groups:
                assigned=np.array(plan["seven_command"]["groups"][group]);ids=assigned[ready[assigned]]
                column=48 if arm.startswith("forward-") else 49
                first_diff=abs(b["actor_input"][ids,column]-a["actor_input"][ids,column])
                changes[group]=dict(k=k,entered=len(ids),changed_input=int((first_diff>1e-6).sum()),**{key:int((abs(b[key][ids]-a[key][ids]).max(1)>1e-5).sum()) for key in ("raw","processed","motor")})
                assert changes[group]["changed_input"]==len(ids)
    report["delivery"]=changes
    dump(folder/"result.json",report)
    print(role,arm,report["complete"],report["passed"],[(n,round(results[n]["steady_mae"],5),results[n]["complete"]) for n in NAMES],flush=True)

if __name__=="__main__":
    plan,ledger=sources()
    for role in ROLES:
        for arm in read(CFG)["arms"]:
            folder=RAW/role/arm
            if "--follow" in sys.argv:
                import time
                while not (folder/"receipt.json").exists():
                    if (ROOT/"records/experiments/walk-speed-tracking/run.log").read_text().rstrip().splitlines()[-1].startswith("EXIT_CODE="):break
                    time.sleep(3)
            if (folder/"receipt.json").exists() and not (folder/"result.json").exists():
                audit(plan,ledger,role,arm)
