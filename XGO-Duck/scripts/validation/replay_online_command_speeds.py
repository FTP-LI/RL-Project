"""Independently recompute direction, survival and foot speed from the native 20-second interval."""
from review_online_second_dwell import ROOT,OUT,STAGE,read,table,rows
import numpy as np
import sys

def compute(role):
    cfg=read(ROOT/"configs/experiments/online_second_dwell_route.json")
    branch=ROOT/cfg["record"]/role
    plan=cfg["seven_command"]
    data={}
    for path in sorted(branch.glob("trace-*.npz")):
        if int(path.stem.split("-")[-1])<=1125:continue
        with np.load(path) as z:
            take=z["control"]>1125
            for key in ("control","mode","quaternion","velocity","angular_velocity","foot_speed","original_feet"):
                data.setdefault(key,[]).append(z[key][take])
    d={k:np.concatenate(v) for k,v in data.items()}
    np.testing.assert_array_equal(d["control"],np.arange(1126,2126))
    entries=d["mode"][0]==2
    assert ((d["mode"]==2)==entries[None]).all()
    results=[];curves=[]
    for command,worlds in plan["groups"].items():
        ids=np.array([w for w in worlds if entries[w]])
        target=np.asarray(plan["commands"][command])
        axis=np.argmax(abs(target))
        q=d["quaternion"][:,ids]
        safe=(1-2*(q[:,:,1:3]**2).sum(2))>=plan["minimum_root_up_z_for_walk_survival"]
        active=np.ones_like(safe)
        active[1:]=np.logical_and.accumulate(safe[:-1],axis=0)
        raw=d["angular_velocity"][:,ids,2] if axis==2 else d["velocity"][:,ids,axis]
        sign=np.sign(target[axis])
        along=np.where(active,raw*sign,0)
        speed=(along.sum(0)/active.sum(0)).mean()
        mask=d["original_feet"][:,ids]&active[:,:,None]
        slip=np.where(mask,d["foot_speed"][:,ids],0).sum((0,2))/mask.sum((0,2))
        result=dict(role=role,command=command,entered=len(ids),mean_along_command=float(speed),
            mean_slip_m_s=float(slip.mean()),upright=int(safe.all(0).sum()))
        results.append(result)
        for lo in range(0,1000,50):
            sl=slice(lo,lo+50)
            curves.append(dict(role=role,command=command,second=lo//50+1,target=abs(target[axis]),
                speed=float(along[sl].sum()/active[sl].sum()),upright=int(safe[:lo+50].all(0).sum())))
    table(OUT/(role+"-axis.csv"),curves)
    return results

if __name__=="__main__":
    if len(sys.argv)>1:
        for r in compute(sys.argv[1]):print(r)
    else:
        scored=rows(OUT/"command-performance.csv")
        checked=[]
        for role in sorted({x["role"] for x in scored}):
            for observed in compute(role):
                score,=[x for x in scored if x["role"]==role and x["command"]==observed["command"]]
                assert observed["entered"]==int(score["entered"])
                for field in ("mean_along_command","mean_slip_m_s"):
                    assert abs(observed[field]-float(score[field]))<1e-5,(role,field,observed[field],score[field])
                checked.append(observed)
        table(OUT/"independent-speeds.csv",checked)
        print("Confirmed",len(checked),"command scores from native traces")
