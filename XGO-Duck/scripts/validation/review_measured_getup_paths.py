"""Inspect the native response to paths generated at the measured control boundary."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
F=ROOT/"records/reports/getup-measured-path-dynamics"


def longest(mask):
    ends=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return int(max(ends[1::2]-ends[::2],default=0))


def tilt(q):
    return np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))


def analyze(seed,coords):
    meta=json.loads((F/f"seed-{seed}.json").read_bytes())
    with np.load(F/f"seed-{seed}-native.npz") as z:
        a=z["measurements"];posed=z["qpos"]
    assert len(a)==meta["physics_samples"] and meta["physics_dt"]==.004 and len(posed)==len(a)
    k=meta["entry_control"]
    if k is None:
        return [],dict(seed=seed,entry=None,end_tilt_deg=meta["end_tilt_deg"])
    with np.load(F/f"seed-{seed}-plan.npz") as z:
        path=z["planned_qpos"]
        np.testing.assert_allclose(z["starting_qpos"],posed[a[:,0]==k-1][-1],atol=1e-7,rtol=0)
    attempts=meta["attempts"]
    np.testing.assert_allclose(attempts[-1]["head_left_right_bw"],a[a[:,0]==k-1][-1,3:6],atol=1e-6,rtol=0)
    assert attempts[-1]["status"]=="planned" and k==attempts[-1]["control"]
    after=a[:,0]>=k;part=a[after];q=posed[after]
    assert len(q)%5==0 and np.isfinite(q).all()
    trace=[];addr=coords["addresses"]
    for i in range(len(q)//5):
        target=path[min(i,len(path)-1)];sl=part[i*5:i*5+5]
        measured=q[i*5+4]
        error=target[addr]-measured[addr]
        worst=int(np.argmax(abs(error)))
        trace.append(dict(seed=seed,control=int(sl[-1,0]),planned_tilt_deg=float(tilt(target[None])[0]),
            measured_tilt_deg=float(sl[-1,7]),mean_head_bw=float(sl[:,3].mean()),
            mean_left_bw=float(sl[:,4].mean()),mean_right_bw=float(sl[:,5].mean()),
            worst_joint=coords["names"][worst],target_rad=float(target[addr[worst]]),
            measured_rad=float(measured[addr[worst]]),max_abs_error_rad=float(abs(error[worst]))))
    difference=np.array([abs(z["planned_tilt_deg"]-z["measured_tilt_deg"])>5 for z in trace])
    hits=np.flatnonzero(np.convolve(difference.astype(int),np.ones(5,dtype=int),"valid")==5)
    bilateral=(part[:,3]<=.01)&(part[:,4]>=.1)&(part[:,5]>=.1)
    conclusion=dict(seed=seed,entry=k,first_five_tick_tilt_gap=trace[hits[0]]["control"] if len(hits) else None,
        max_bilateral_ms=4*longest(bilateral),end_tilt_deg=float(part[-1,7]),
        planned_end_tilt_deg=float(tilt(path[-1:])[0]),final_head_bw=float(part[-1,3]))
    return trace,conclusion


def main():
    coords=json.loads((F/"joint-map.json").read_bytes())
    rows=[];summary=[]
    for seed in (1262,1263):
        trace,result=analyze(seed,coords);rows+=trace;summary.append(result)
    if rows:
        with (F/"native-tracking.csv").open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (F/"tracking-summary.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    main()
