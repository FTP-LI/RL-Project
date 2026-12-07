"""Align same-world success/failure pairs by physical rotation; split unsupported angle into air and body tilt."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from roll_metrics import rotation
from trace_full_route_admission import checked,table


def main(stage):
    root=Path.cwd();out=root/"records/reports/live-first-support-full-route"
    with (out/(stage+"-worlds.csv")).open() as f:
        labels={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    with (out/(stage+"-landing.csv")).open() as f:fail=list(csv.DictReader(f))
    node=json.loads((root/"project.json").read_bytes())["goal_execution"][stage]
    src=root/node["collection"];checked(src,node["collection_sha256"])
    col=json.loads(src.read_bytes())
    roles=sorted(col["branches"])
    pairs={}
    for r in fail:
        w=int(r["world"]);other=next(role for role in roles if role!=r["role"])
        if int(labels[other,w]["landing_latch"])>=0:pairs[w]=(r["role"],other)
    assert pairs
    worlds=sorted(pairs)
    states={}
    contact_totals={}
    checkpoints=np.arange(15,346,15)
    for role in roles:
        chunks=col["branches"][role]["chunks"]
        data=[];ground=[];ticks=[];head=[];feet=[]
        for part in chunks:
            if part["last"]<600 or part["first"]>1050:continue
            file=src.parent/role/part["file"];checked(file,part["sha256"])
            with np.load(file) as z:
                ok=(z["control"]>=600)&(z["control"]<=1050)
                data.append(z["quaternion"][ok][:,worlds]);ground.append(z["ground_contact"][ok][:,worlds]);ticks.append(z["control"][ok]);head.append(z["head_contact"][ok][:,worlds]);feet.append(z["original_feet"][ok][:,worlds])
        q=np.concatenate(data);touch=np.concatenate(ground);clock=np.concatenate(ticks)
        np.testing.assert_array_equal(clock,np.arange(600,1051))
        rot=rotation(q.reshape(-1,4)).reshape(*q.shape[:2],3,3)
        lateral=np.maximum(np.linalg.norm(rot[:,:,:2,1],axis=-1),1e-6)
        forward=(rot[:,:,0,0]*rot[:,:,1,1]-rot[:,:,1,0]*rot[:,:,0,1])/lateral
        pitch=np.arctan2(-rot[:,:,2,0],forward)
        delta=np.degrees((np.diff(pitch,axis=0,prepend=pitch[:1])+np.pi)%(2*np.pi)-np.pi)
        flat=np.clip((.866-np.abs(rot[:,:,2,1]))/(.866-.5),0,1)
        weight=flat**2*(3-2*flat)
        h=np.concatenate(head);f=np.concatenate(feet)
        foot=f.any(axis=-1)
        classes={"air":~touch,"head_only":touch&h&~foot,"feet_only":touch&~h&foot,"head_and_feet":touch&h&foot,"other_ground":touch&~h&~foot}
        assert np.all(sum(v.astype(int) for v in classes.values())==1)
        categories={k:np.cumsum(np.maximum(delta,0)*v,axis=0) for k,v in classes.items()}
        angle=np.cumsum(delta,axis=0)
        air=np.cumsum(np.maximum(delta,0)*(1-touch.astype(float)),axis=0)
        tilt=np.cumsum(np.maximum(delta,0)*touch*(1-weight),axis=0)
        support=np.cumsum(np.where(delta<0,delta,delta*weight*touch),axis=0)
        np.testing.assert_allclose(support+air+tilt,angle,atol=2e-5)
        for j,w in enumerate(worlds):
            until=int(labels[role,w]["landing_latch"])
            end=until-600+1 if until>=0 else len(clock)
            for deg in checkpoints:
                crossed=np.flatnonzero(angle[:end,j]>=deg)
                if not len(crossed):continue
                ix=int(crossed[0]);frac=(deg-angle[ix-1,j])/(angle[ix,j]-angle[ix-1,j])
                def interpolate(v):return v[ix-1,j]+frac*(v[ix,j]-v[ix-1,j])
                if deg in (180,210):contact_totals[role,w,deg]={k:interpolate(v) for k,v in categories.items()}
                states[role,w,deg]=(20*(ix-1+frac),interpolate(air),interpolate(tilt),interpolate(support))
    rows=[]
    for w,(bad,good) in pairs.items():
        for deg in checkpoints:
            if (good,w,deg) not in states or (bad,w,deg) not in states:continue
            a=states[bad,w,deg];b=states[good,w,deg]
            np.testing.assert_allclose(a[1]+a[2]-b[1]-b[2],b[3]-a[3],atol=2e-5)
            rows.append(dict(world=w,command=labels[bad,w]["command"],failed_role=bad,successful_role=good,
                geometric_deg=deg,failed_time_ms=a[0],successful_time_ms=b[0],failed_air_deg=a[1],successful_air_deg=b[1],
                failed_oblique_deg=a[2],successful_oblique_deg=b[2],excess_air_deg=a[1]-b[1],
                excess_oblique_deg=a[2]-b[2],support_deficit_deg=b[3]-a[3]))
    table(out/(stage+"-angle-aligned.csv"),rows)
    sectors=[]
    for w,(bad,good) in pairs.items():
        for kind in ("air","head_only","feet_only","head_and_feet","other_ground"):
            a=contact_totals[bad,w,210][kind]-contact_totals[bad,w,180][kind]
            b=contact_totals[good,w,210][kind]-contact_totals[good,w,180][kind]
            sectors.append(dict(world=w,failed_role=bad,successful_role=good,contact=kind,failed_positive_deg=a,successful_positive_deg=b,difference_deg=a-b))
    table(out/(stage+"-contact-180-210.csv"),sectors)
    print(stage,"pairs",len(pairs),{k:round(float(np.mean([r["difference_deg"] for r in sectors if r["contact"]==k])),2) for k in categories})
    for deg in (30,60,90,180,330):
        group=[r for r in rows if r["geometric_deg"]==deg]
        print(deg,len(group),[round(float(np.median([r[k] for r in group])),2) for k in
                    ("excess_air_deg","excess_oblique_deg","support_deficit_deg")])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");main(p.parse_args().stage)
