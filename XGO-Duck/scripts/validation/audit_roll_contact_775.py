"""Compare immutable snapshot replays using the recorded official latch and access flags."""
import sys,csv
import numpy as np
from analyze_walk_speed_tracking import ROOT,digest,read,dump,table
STAGE="roll-contact-775"
RAW=ROOT/"records/evaluations"/STAGE
OUT=ROOT/"records/reports"/STAGE
CFG=ROOT/"configs/experiments/roll_contact_775.json"
def collect(role="selected-first",controls=False):
    folder=OUT if role=="selected-first" else OUT/role
    folder.mkdir(parents=True,exist_ok=True)
    cfg=read(CFG);spec=read(CFG.with_name("roll_contact_775_candidate.json"))
    stage=read(ROOT/"project.json")["goal_execution"]
    assert digest(CFG)==stage["roll_contact_775"]["protocol_sha256"]
    assert digest(CFG.with_name("roll_contact_775_candidate.json"))==stage["roll_contact_775"]["candidate_sha256"]
    node=stage[cfg["source"]];plan=read(ROOT/node["protocol"])
    assert digest(ROOT/node["collection"])==node["collection_sha256"]
    branch=read(ROOT/node["collection"])["branches"][role]
    orig=ROOT/plan["record"]/role
    receipt=read(orig/"entry-file.json")
    assert receipt["sha256"]==cfg["snapshots"][cfg["source"]+"/"+role]==digest(orig/receipt["file"])
    item=next(x for x in branch["chunks"] if x["last"]==600)
    assert digest(orig/item["file"])==item["sha256"]
    with np.load(orig/item["file"]) as z:
        entering=(z["roll_phase"][-1]==1)&(z["mode"][-1]==1)
        start=z["qpos"][-1]
    groups=plan["seven_command"]["groups"]
    arms=spec["comparison"]+([] if controls else spec["arms"])
    paths=[RAW/arm/role/"entry" for arm in arms]
    ready=[np.load(p/"boundary.npz")["ready"] if (p/"boundary.npz").exists() else None for p in paths]
    assert controls or (ready[-1] is None and all(x is not None for x in ready[:-1]))
    pool=[w for w in groups["strafe-right"] if w!=775 and all(x[w] for x in ready[:2]) and w in branch["command_entry_worlds"]]
    ref=min(pool,key=lambda w:np.linalg.norm(start[w,7:]-start[775,7:]))
    print("reference",ref)
    tail=[];events=[];totals=[];doses=[];pop=[];loads=[];poses={};proofs={}
    for arm,p,y in zip(arms,paths,ready):
        partial=y is None
        if partial:
            assert arm=="candidate-b"
            guard,=(p/"protected").glob("head-protection-*.npz")
            with np.load(guard) as z:
                assert z["control"]==700 and list(z["world"])==[196] and z["active"][0]
                assert z["head_penetration_m"][0]>z["limit_m"]==plan["roll_route"]["roll"]["criteria"]["head_penetration_max_m"]
                stop=dict(world=196,step=700,limit_m=z["limit_m"].item(),depth_m=z["head_penetration_m"][0].item(),
                          height=z["height"][0].item(),head=z["head_contact"][0].item(),feet=z["foot_contact"][0].tolist())
            (folder/"guard.npz").write_bytes(guard.read_bytes())
            manifest={"window.npz":digest(p/"window.npz"),"guard.npz":digest(guard)}
            rec=dict(eligible=None,admission=dict.fromkeys(groups))
        else:
            manifest=read(p/"proof.json")
            assert all(digest(p/n)==h for n,h in manifest.items())
            rec=read(p/"entry-file.json");assert rec["source"]==receipt["sha256"]
            assert rec["admission"]=={k:int(y[v].sum()) for k,v in groups.items()}
            with np.load(p/"landing.npz") as z:
                landed=z["landed"];assert not (y&~landed).any()
        with np.load(p/"window.npz") as z:x=dict(z)
        np.testing.assert_array_equal(x["k"],np.arange(601,671))
        np.testing.assert_array_equal(x["ms"],np.arange(361,1001))
        if (p/"targets.npz").is_file():
            manifest["targets.npz"]=digest(p/"targets.npz")
            with np.load(p/"targets.npz") as z:
                assert list(z["k"])==list(range(622,630))
                for k,m,b,a in zip(z["k"],z["mask"],z["before"],z["after"]):
                    np.testing.assert_array_equal(m,entering)
                    np.testing.assert_allclose(a[m],x["actual"][k-600,m,6],rtol=0,atol=3e-5)
                    np.testing.assert_allclose(a[m]-b[m],-.002,atol=1e-6,rtol=0)
                    doses.append(dict(arm=arm,k=k,n=m.sum(),before775=b[775],after775=a[775],mean_change=(a-b)[m].mean()))
        else:assert partial or arm.startswith("original")
        proofs[arm]=manifest
        peak=x["weighted"].max(0)
        # The ms ending on a control boundary describes the solve just before it.
        # The next ms starts from that boundary. Do not conflate the two samples.
        mask=(x["ms"]>460)&(x["ms"]<=920)
        headtime=(x["load"][mask,:,1]>.01).sum(0)
        misses=(~x["ground"][23:46]).sum(0)
        head_gaps=(~x["ground"][23:30]).sum(0)
        if not partial:
            with np.load(p/"boundary.npz") as z:eligible=z["eligible"]
        for i in range(896):
            pop.append(dict(arm=arm,world=i,roll_entry=int(entering[i]),landed=None if partial else int(landed[i]),ready=None if partial else int(y[i]),
              eligible=None if partial else int(eligible[i]),peak_to_670=peak[i],missed=misses[i],head_window_missed=head_gaps[i],head_ms=headtime[i]))
        totals.append(dict(arm=arm,assigned=896,rolling=int(entering.sum()),landed=None if partial else int(landed.sum()),ready=None if partial else int(y.sum()),eligible=rec["eligible"],
            peak775=peak[775],ready775=None if partial else int(y[775]),miss775=int(misses[775]),head775=int(headtime[775]),
            mean_miss=float(misses[entering].mean()),mean_head_miss=float(head_gaps[entering].mean()),**rec["admission"]))
        for w in (775,ref,196):
            poses[arm+"_"+str(w)]=x["qpos"][:,w]
            for i in range(70):
                tail.append(dict(arm=arm,world=w,k=int(x["k"][i]),height_m=x["qpos"][i,w,2],omega_rad_s=np.linalg.norm(x["qvel"][i,w,3:6]),ground=int(x["ground"][i,w]),head=int(x["head"][i,w]),feet=int(x["feet"][i,w].sum()),angle=x["angle"][i,w],weighted=x["weighted"][i,w],pitch=x["qpos"][i,w,13],head_target=x["actual"][i,w,6]))
            for i,ms in enumerate(x["ms"]):
                loads.append(dict(arm=arm,world=w,ms=ms,ground=x["load"][i,w,0],head=x["load"][i,w,1],left=x["load"][i,w,2],right=x["load"][i,w,3],vz=x["vz"][i,w]))
            for k in range(619,650):
                i=k-601;j=(k-618)*20;live=x["load"][:,w,0]>.01
                events.append(dict(arm=arm,world=w,k=k,ground=int(x["ground"][i,w]),head=int(x["head"][i,w]),feet=int(x["feet"][i,w].any()),
                    angle=x["angle"][i,w],weighted=x["weighted"][i,w],lost=(x["angle"][i,w]-x["angle"][i-1,w])-(x["weighted"][i,w]-x["weighted"][i-1,w]),
                    load_ms=live[j-20:j].sum(),before=x["load"][j-1,w,0],next_load=x["load"][j,w,0],
                    delay=int(np.flatnonzero(live[j:])[0]) if live[j:].any() else None,head_pitch=x["qpos"][i,w,13],target=x["actual"][i,w,6]))
        print(totals[-1])
    for file,rows in [("motion",tail),("summary",totals),("events",events),("loads",loads),("worlds",pop),("delivery",doses)]:
        if rows and not controls:table(folder/(file+".csv"),rows)
    if not controls:np.savez_compressed(folder/"poses.npz",**poses)
    info=dict(restore=receipt,reference=ref,files=proofs,seed=1257,learning_updates=0,hardware_io=False)
    if len(arms)==4:
        a,b,c,_=ready
        info.update(original_switches=int((a!=b).sum()),original_total=int(a.sum()+b.sum()),candidate_total=None,
            gained_a=int((~a&~b&c).sum()),lost_a=int((a&b&~c).sum()),stop=stop,passed=False,adopted=False,speed_retested=False)
        table(folder/"differences.csv",[dict(world=w,original_a=int(a[w]),original_b=int(b[w]),candidate_a=int(c[w]),
            candidate_b=None,command=next(k for k,v in groups.items() if w in v)) for w in range(896) if len({a[w],b[w],c[w]})>1])
        print({k:v for k,v in info.items() if k not in ("files","restore")})
    dump(folder/("controls.json" if controls else "decision.json"),info)
if __name__=="__main__":collect(controls="--controls" in sys.argv)
