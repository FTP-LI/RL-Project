"""Rebuild signed one-second speeds from both unmodified native development traces."""
from pathlib import Path
import csv,hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
STAGE="walk-speed-tracking"
OUT=ROOT/"records/reports"/STAGE
EXP=ROOT/"records/experiments"/STAGE
RAW=ROOT/"records/evaluations"/STAGE
CFG=ROOT/"configs/experiments/walk_speed_tracking.json"
SOURCE=ROOT/"records/reports/online-standing-transfer"
ROLES=("selected-first","selected-repeat")
NAMES=("forward","strafe-left","strafe-right")
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def dump(p,obj):p.write_bytes((json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())
def table(p,rows):
    with p.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
def sources():
    src=read(ROOT/"project.json")["goal_execution"]["online_standing_transfer"]
    for key in ("protocol","collection","decision","result"):
        assert digest(ROOT/src[key])==src[key+"_sha256"]
    cfg=read(ROOT/src["protocol"])
    assert cfg["environment"]["seed"]==1257 and src["both_repeats_passed"]
    return cfg,read(ROOT/src["collection"])
def main():
    cfg,ledger=sources()
    summary=[];records=[];blocks=[]
    for role in ROLES:
        folder=ROOT/cfg["record"]/role
        pieces=[]
        for chunk in ledger["branches"][role]["chunks"]:
            if chunk["last"]<=1125:continue
            path=folder/chunk["file"]
            assert digest(path)==chunk["sha256"]
            with np.load(path) as z:
                ix=z["control"]>1125
                pieces.append({k:z[k][ix] for k in ("control","mode","velocity","quaternion")})
        tr={k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
        np.testing.assert_array_equal(tr["control"],np.arange(1126,2126))
        with np.load(folder/"first-target-1125.npz") as f:
            mode=f["mode"];inputs=f["actor_input"]
        for name in NAMES:
            group=np.array(cfg["seven_command"]["groups"][name])
            ids=group[mode[group]==2]
            assert np.all(tr["mode"][:,ids]==2)
            assert (1-2*(tr["quaternion"][:,ids,1:3]**2).sum(2)>=cfg["seven_command"]["minimum_root_up_z_for_walk_survival"]).all()
            axis=0 if name=="forward" else 1
            target=cfg["seven_command"]["commands"][name][axis]
            speed=tr["velocity"][:,ids,axis].astype(float).T*np.sign(target)
            t=abs(target);b=speed.reshape(len(ids),20,50).mean(2)
            old=[float(row["speed"]) for row in csv.DictReader((SOURCE/(role+"-axis.csv")).open()) if row["command"]==name]
            np.testing.assert_allclose(b.mean(0),old,rtol=0,atol=2e-7)
            for j in range(20):
                blocks.append(dict(role=role,command=name,second=j+1,mean=b[:,j].mean(),p10=np.percentile(b[:,j],10),p90=np.percentile(b[:,j],90)))
            for w,v in zip(ids,b):
                records.append(dict(role=role,command=name,world=w,**{f"s{i+1:02}":a for i,a in enumerate(v)}))
            e=t-b
            row=dict(role=role,command=name,n=len(ids),target=t,first_s=b[:,0].mean(),s2_4=b[:,1:4].mean(),s5=b[:,4].mean(),s6_20=b[:,5:].mean(),full=b.mean(),
                first_gap_m=e[:,0].mean(),s2_4_gap_m=e[:,1:4].sum(1).mean(),s5_gap_m=e[:,4].mean(),s6_20_gap_m=e[:,5:].sum(1).mean(),gap_m=e.sum(1).mean(),
                steady_under=int((e[:,5:].mean(1)>0).sum()),block_mae=abs(e).mean(),steady_mae=abs(e[:,5:]).mean(),first_input=inputs[ids,48+axis].mean().item())
            summary.append(row)
            print(role,name,len(ids),*(round(row[k],5) for k in ("first_s","s2_4","s5","s6_20","full","first_gap_m","s6_20_gap_m","gap_m","steady_under")))
    table(OUT/"phases.csv",summary);table(OUT/"seconds.csv",blocks);table(OUT/"per-world.csv",records)
    dump(OUT/"actor-inputs.json",ledger["forward_input_readback"])
if __name__=="__main__":main()
