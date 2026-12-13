"""Publish only measured landing frames and verified outcomes, preserving any guard interruption."""
from analyze_walk_speed_tracking import ROOT,digest,read,dump,table
import numpy as np
import csv,sys
STAGE="roll-landing-196"
RAW=ROOT/"records/evaluations"/STAGE
OUT=ROOT/"records/reports"/STAGE
CFG=ROOT/"configs/experiments/roll_landing_196.json"
CAND=CFG.with_name("roll_landing_196_candidate.json")
def audit(role="selected-first",diagnostic=False):
    cfg=read(CFG);rule=read(CAND)
    run=read(ROOT/"project.json")["goal_execution"]["roll_landing_196"]
    assert digest(CFG)==run["protocol_sha256"]==rule["source"]
    assert digest(CAND)==run["candidate_sha256"] and digest(OUT/"archived.csv")==rule["evidence"]
    assert digest(ROOT/"scripts/validation/candidate_roll_landing_196.py")==rule["code"]
    plan=read(ROOT/"configs/experiments/walk_speed_route.json")
    groups=plan["seven_command"]["groups"]
    src=ROOT/plan["record"]/role
    snapshot=digest(src/"roll-entry-state.pt")
    assert snapshot==cfg["snapshots"][cfg["source"]+"/"+role]
    root=OUT if role==cfg["role"] else OUT/role
    root.mkdir(exist_ok=True)
    with np.load(src/"trace-0501-0600.npz") as z:enter=(z["mode"][-1]==1)&(z["roll_phase"][-1]==1)
    assignment={w:name for name,ids in groups.items() for w in ids}
    assert len(assignment)==896
    arms=cfg["arms"] if role==cfg["role"] else rule["reference"]
    arms=arms+([] if diagnostic else rule["arms"])
    stats=[];series=[];sub=[];doses=[];pop=[];proof={};admit={};poses={};guards=[]
    for arm in arms:
        p=RAW/arm/role/"entry";partial=(p/"stop.json").exists()
        start=read(p/"start.json");assert start["source"]==snapshot and start["restored"]
        if not partial:
            for name,h in read(p/"proof.json").items():assert digest(p/name)==h
            rec=read(p/"entry-file.json");assert rec["source"]==snapshot
            with np.load(p/"boundary.npz") as z:
                ready=z["ready"];eligible=z["eligible"]
            with np.load(p/"landing.npz") as z:land=z["landed"]
            assert (ready<=land).all() and (land<=enter).all() and (eligible<=ready).all()
            assert rec["admission"]=={k:int(ready[v].sum()) for k,v in groups.items()}
            admit[arm]=ready
        else:
            guard,=(p/"protected").glob("*.npz")
            with np.load(guard) as z:
                for idx,w in enumerate(z["world"]):
                    guards.append(dict(arm=arm,k=int(z["control"]),world=int(w),depth_mm=1000*float(z["head_penetration_m"][idx])))
            rec={"admission":dict.fromkeys(groups),"eligible":None}
        proof[arm]={f.name:digest(f) for f in p.glob("*") if f.is_file()}
        with np.load(p/"window.npz") as z:t=dict(z)
        n=len(t["k"])
        assert n>=100 and np.array_equal(t["k"],np.arange(601,601+n))
        assert np.all(np.diff(t["ms"])==t["dt"][1:])
        assert np.all(t["dt"]==np.where(t["ms"]<=1200,1,2))
        assert np.isfinite(t["load"]).all() and (t["load"]>=0).all()
        touched=np.zeros(896,dtype=bool)
        if arm.startswith("candidate"):
            with np.load(p/"ankle.npz") as z:
                assert list(z["k"])==[659,660,661]
                for k,m,a,b in zip(z["k"],z["changed"],z["prior"],z["actual"]):
                    np.testing.assert_array_equal(m,(a>rule["cap_rad"])&enter)
                    np.testing.assert_allclose(np.where(m,rule["cap_rad"],a),b,atol=1e-6,rtol=0)
                    np.testing.assert_allclose(t["actual"][k-600,:,13],b,atol=1e-6,rtol=0)
                    touched |=m
                    doses.append(dict(arm=arm,control=k,readback=k+1,worlds=m.sum(),changed196=int(m[196]),prior196=a[196],actual196=b[196]))
        rates=np.max(np.maximum(-t["angular_velocity"][66:70,:,1],0),axis=0)
        for w in range(896):
            pop.append(dict(arm=arm,world=w,command=assignment[w],entry=int(enter[w]),landed=None if partial else int(land[w]),
                ready=None if partial else int(ready[w]),eligible=None if partial else int(eligible[w]),changed=int(touched[w]),
                reverse=rates[w],ankle_peak=t["actual"][59:62,w,13].max(),measured663=t["qpos"][62,w,20]))
        stats.append(dict(arm=arm,rolling=enter.sum(),landed=None if partial else land.sum(),ready=None if partial else ready.sum(),
                    eligible=rec["eligible"],changed=touched.sum(),changed196=int(touched[196]),reverse196=rates[196],
                    ready196=None if partial else int(ready[196]),ready861=None if partial else int(ready[861]),**rec["admission"]))
        for w in (cfg["focus"],cfg["reference"]):
            poses[arm+"_"+str(w)]=t["qpos"][:100,w]
            for l,ms in enumerate(t["ms"]):
                if 980<ms<=2000:
                    sub.append(dict(arm=arm,world=w,end_ms=ms,dt_ms=t["dt"][l],left=t["load"][l,w,2],right=t["load"][l,w,3]))
            for k in range(640,701):
                i=k-601
                m=(t["ms"]>(k-601)*20)&(t["ms"]<=(k-600)*20)
                assert t["dt"][m].sum()==20
                avg=np.average(t["load"][m,w],axis=0,weights=t["dt"][m].astype(float))
                v=t["angular_velocity"][i,w];q=t["qpos"][i,w]
                series.append(dict(arm=arm,world=w,k=k,time_s=(k-600)*.02,left_bw=avg[2],right_bw=avg[3],left=int(t["foot_contact"][i,w,0]),right=int(t["foot_contact"][i,w,1]),
                    wx=v[0],pitch_rate=v[1],wz=v[2],omega=np.linalg.norm(v),head_mm=1000.*float(t["head_z"][i,w]),root_mm=1000.*float(t["height"][i,w]),
                    head_depth_mm=1000.*float(t["head_penetration_m"][i,w]),tilt=np.rad2deg(np.arccos(np.clip(1.-2.*float(q[4]**2+q[5]**2),-1,1))),
                    ankle_target=t["actual"][i,w,13],ankle=q[20],weighted=t["weighted"][i,w],hold=t["dwell"][i,w]))
        print(stats[-1])
    base=dict(source=snapshot,geometry=rule["evidence"],arms=arms,reference=cfg["reference"],hardware_io=False,learning_updates=0,inputs=proof,guards=guards)
    a,b=[admit[k] for k in rule["reference"]]
    base.update(original_total=int(a.sum()+b.sum()),original_flips=int((a!=b).sum()))
    if not diagnostic:
        checks=all(k in admit for k in rule["arms"])
        if checks:
            c,d=[admit[k] for k in rule["arms"]]
            base.update(candidate_total=int(c.sum()+d.sum()),candidate_flips=int((c!=d).sum()),
                gained=int((~a&~b&c&d).sum()),lost=int((a&b&~c&~d).sum()))
            checks=base["candidate_total"]>=base["original_total"] and base["candidate_flips"]<=base["original_flips"]
        base["passed"]=bool(checks and not guards and all(t["landed"]>=812 and min(t[n] for n in groups)>=122 for t in stats if t["arm"] in rule["arms"]))
    for file,values in [("summary",stats),("series",series),("solver",sub),("worlds",pop),("delivery",doses)]:
        if values:table(root/(file+".csv"),values)
    np.savez_compressed(root/"poses.npz",**poses)
    dump(root/("diagnosis.json" if diagnostic else "decision.json"),base)
    print({k:v for k,v in base.items() if k!="inputs"})
if __name__=="__main__":audit(diagnostic="--diagnosis" in sys.argv)
