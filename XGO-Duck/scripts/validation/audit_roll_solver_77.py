"""Compare all solver readbacks for 77, validate group counts separately from roll admission."""
from analyze_walk_speed_tracking import ROOT,read,dump,table,digest
import numpy as np
import sys
STAGE="roll-solver-77"
RAW=ROOT/"records/evaluations"/STAGE
OUT=ROOT/"records/reports"/STAGE
CFG=ROOT/"configs/experiments/roll_solver_77.json"
def audit(role,original):
    spec=read(CFG);plan=read(ROOT/"configs/experiments/walk_speed_route.json")
    conf=CFG.with_name("roll_solver_77_candidate.json")
    folder=OUT if role=="selected-first" else OUT/role
    folder.mkdir(exist_ok=True)
    src=ROOT/plan["record"]/role
    sha=digest(src/"roll-entry-state.pt")
    assert sha==spec["snapshots"][spec["source"]+"/"+role]
    groups=plan["seven_command"]["groups"]
    with np.load(src/"trace-0501-0600.npz") as z:
        enter=(z["mode"][-1]==1)&(z["roll_phase"][-1]==1)
        q0=z["qpos"][-1,77];v0=z["qvel"][-1,77]
    arms=spec["arms"]+([] if original else read(conf)["arms"])
    stats=[];pop=[];track=[];probes=[];pairs=[];ready={};proof={};poses={};details={};snap={};raw={}
    stop={};fall=[];spread=[];old=None
    for n in arms:
        path=RAW/n/role/"entry"
        assert read(path/"start.json")["source"]==sha
        for file in ("start.npz","restored.npz"):
            with np.load(path/file) as initial:
                for k in initial.files:
                    if n!=arms[0]:
                        with np.load(RAW/arms[0]/role/"entry"/file) as ref:
                            np.testing.assert_array_equal(initial[k],ref[k])
        partial=(path/"stop.json").exists()
        if partial:
            assert n=="candidate-b"
            last=read(path/"stop.json")
            guard=next((path/"protected").glob("*.npz"))
            with np.load(guard) as z:
                assert list(z["world"])==[196] and int(z["control"])==last["k"]==697
                assert z["head_penetration_m"].item()>z["limit_m"].item()==spec["max_penetration"]
                stop[n]=dict(world=196,step=697,depth_mm=float(z["head_penetration_m"].item())*1000)
            (folder/"guard.npz").write_bytes(guard.read_bytes())
            proof[n]={f.name:digest(f) for f in path.glob("*") if f.is_file()}
            proof[n]["guard.npz"]=digest(guard)
        else:
            proof[n]=read(path/"proof.json")
            for f,h in proof[n].items():assert digest(path/f)==h
            if n.startswith("candidate"):
                assert read(path/"permutation.json")==dict(solves=1200,worlds=896,faults=0,original_graph=True)
                proof[n]["permutation.json"]=digest(path/"permutation.json")
            rec=read(path/"entry-file.json")
            assert rec["source"]==sha and rec["sha256"]==digest(path/"command-entry.pt")
        t=dict(np.load(path/"window.npz"));v=dict(np.load(path/"solver.npz"))
        assert list(v['ms'])==list(range(1,921)) and list(t["k"])==list(range(601,698 if partial else 741))
        assert np.isfinite(v["load"]).all() and (v["load"]>=0).all()
        for k in ["qvel","qpos"]:np.testing.assert_array_equal(t[k][:46,77],v[k][19::20])
        np.testing.assert_array_equal(v["points"][20::20,0]>0,t["ground_contact"][:45,77])
        np.testing.assert_array_equal(v["points"][20::20,1]>0,t["head_contact"][:45,77])
        raw[n]=v
        snap[n]=dict(np.load(path/"start.npz"))
        np.testing.assert_array_equal(snap[n]["qpos"],q0)
        np.testing.assert_array_equal(snap[n]["qvel"],v0)
        if partial:
            stats.append(dict(arm=n,enter=enter.sum(),landed=None,ready=None,eligible=None,ready77=None,**dict.fromkeys(groups)))
        else:
            with np.load(path/"boundary.npz") as z:keep=z["ready"];eligible=z["eligible"]
            with np.load(path/"landing.npz") as z:land=z["landed"]
            ready[n]=keep
            assert (eligible<=keep).all() and (keep<=land).all() and (land<=enter).all()
            assert rec["admission"]=={k:int(keep[vv].sum()) for k,vv in groups.items()}
            assert rec["roll_complete"]==int(keep.sum())
            stats.append(dict(arm=n,enter=enter.sum(),landed=land.sum(),ready=keep.sum(),eligible=eligible.sum(),ready77=int(keep[77]),**rec["admission"]))
            for group,ids in groups.items():
                for w in ids:pop.append(dict(arm=n,group=group,world=w,entered=int(enter[w]),landed=int(land[w]),ready=int(keep[w]),eligible=int(eligible[w]),peak=t["weighted"][:59,w].max()))
        for k in range(624,698):
            i=k-601
            fall.append(dict(arm=n,k=k,left=int(t["foot_contact"][i,196,0]),right=int(t["foot_contact"][i,196,1]),head=int(t["head_contact"][i,196]),height_mm=1000.*float(t["head_z"][i,196]),pitch=t["angular_velocity"][i,196,1],omega=np.linalg.norm(t["angular_velocity"][i,196]),depth_mm=1000.*float(t["head_penetration_m"][i,196]),angle=None if partial and k==697 else t["angle"][i,196],weighted=None if partial and k==697 else t["weighted"][i,196]))
        if n.endswith("-b"):
            for i in range(60):
                row={}
                for key in ("actual","qvel","ground_contact","weighted"):
                    row[key]=int((t[key][i]!=old[key][i]).reshape(896,-1).any(1).sum())
                spread.append(dict(group=n[:-2],k=i+601,**row))
        else:old=t
        poses[n+"_196"]=t["qpos"][:97,196]
        poses[n]=t["qpos"][:59,77]
        details[n]=read(path/"contacts.json")
        for i in range(59):
            k=i+601
            u=t["angular_velocity"][i,77]
            track.append(dict(arm=n,k=k,ground=int(t["ground_contact"][i,77]),head=int(t["head_contact"][i,77]),left=int(t["foot_contact"][i,77,0]),right=int(t["foot_contact"][i,77,1]),angle=t["angle"][i,77],weighted=t["weighted"][i,77],wx=u[0],wy=u[1],wz=u[2]))
        for i in range(920):
            probes.append(dict(arm=n,ms=i+1,step=601+i//20,points=v['points'][i,0],head_points=v["points"][i,1],left_points=v["points"][i,2],right_points=v["points"][i,3],iterations=v["solver_niter"][i],constraints=v["nefc"][i],total=v["load"][i,0],head=v["load"][i,1],left=v["load"][i,2],right=v["load"][i,3],wx=v["qvel"][i,3],wy=v["qvel"][i,4],wz=v["qvel"][i,5]))
        raw[n]["target"]=np.repeat(t["actual"][:46,77],20,axis=0)
        print(stats[-1],t["weighted"][:59,77].max(),np.where(~t["ground_contact"][23:46,77])[0]+624)
    summary={}
    for tag in ["original"]+([] if original else ["candidate"]):
        n,m=[tag+"-"+suffix for suffix in "ab"]
        a,b=raw[n],raw[m]
        for field,val in snap[n].items():np.testing.assert_array_equal(val,snap["original-a"][field],err_msg=field)
        for field,val in snap[n].items():np.testing.assert_array_equal(val,snap[m][field],err_msg=field)
        for i in range(920):
            delta={k:float(np.max(np.abs(a[k][i]-b[k][i]))) for k in a if k!="ms"}
            omega=np.abs(a["qvel"][i,3:6]-b["qvel"][i,3:6])
            pairs.append(dict(group=tag,ms=i+1,step=601+i//20,max_omega=float(omega.max()),**delta))
        if m in stop:
            summary[tag]=dict(total=None,switches=None,both=None,minimum=None)
            continue
        summary[tag]=dict(total=int(ready[n].sum()+ready[m].sum()),switches=int((ready[n]^ready[m]).sum()),both=int((ready[n]&ready[m]).sum()),minimum=int(min(min(x[k] for k in groups) for x in stats if x["arm"] in (n,m))))
        print(tag,summary[tag])
    for name,rows in [("guard-196",fall),("spread",spread),("solver",probes),("differences",pairs),("controls",track),("worlds",pop),("summary",stats)]:table(folder/(name+".csv"),rows)
    np.savez_compressed(folder/"poses.npz",**poses)
    np.savez_compressed(folder/"first-ms.npz",**{n+"_"+k:v[:20] for n in arms for k,v in raw[n].items()},**{n+"_initial_"+k:v for n in arms for k,v in snap[n].items()})
    dump(folder/"contacts.json",{n:details[n][0] for n in arms})
    ok=None
    if not original:
        rule=read(conf);x=summary["original"];y=summary["candidate"]
        ok=bool(not stop and y["total"]>=max(rule["required_total"],x["total"]) and y["switches"]<=min(rule["max_switches"],x["switches"]) and all(v["ready"]>=812 and v["landed"]>=812 and min(v[k] for k in groups)>=122 for v in stats if v['arm'] in rule['arms']))
    dump(folder/("original.json" if original else "decision.json"),dict(role=role,source=sha,guards=stop,summary=summary,files=proof,passed=ok,hardware_io=False,learning_updates=0))
    print("entry gate",ok)
if __name__=="__main__":
    audit(sys.argv[1],"--original" in sys.argv)
