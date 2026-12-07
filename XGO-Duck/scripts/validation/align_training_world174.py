"""Align three real 4 ms releases of the same training pose, through the rise and handoff."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"records/reports"
OUT=BASE/"getup-knee-capacity-training"

def first_sustained(mask,n):
    if len(mask)<n:return None
    matches=np.flatnonzero(np.convolve(mask.astype(int),np.ones(n,int),"valid")==n)
    return int(matches[0]) if len(matches) else None

def rows_to_file(name,rows):
    with (OUT/name).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    bank=BASE/"getup-portable-entry-bank/seed-1263"
    paths=[("bank",bank/"world-174.npz",bank/"world-174.json")]
    for label,stage in (("current_horizon","getup-front-edge-horizon-training"),("cached_entry","getup-knee-capacity-training")):
        folder=BASE/stage/"seed-1263-world-174";paths.append((label,folder/"unmodified.npz",folder/"receipt.json"))
    data={};notes=[];events=[]
    for role,p,receipt in paths:
        info=json.loads(receipt.read_bytes())
        assert info["world"]==174 and info["seed"]==1263
        if role!="bank":assert not info["triggered"]  # No candidate fork. The cached release still uses the hip-only control.
        with np.load(p) as z:a=z["measurements"];q=z["qpos"]
        assert a.shape==(1880,9) and q.shape==(1880,21)
        grav=q[:,3:7].astype(float);grav/=np.linalg.norm(grav,axis=1,keepdims=True)
        gyro=np.r_[np.inf,2*np.arccos(np.clip(abs((grav[1:]*grav[:-1]).sum(1)),0,1))/.004]
        ok=(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)&(gyro<=1)
        misses=np.flatnonzero(~ok);hold=4*(len(ok)-1-misses[-1])
        start=first_sustained(ok,125)
        data[role]=(a,q,gyro)
        notes.append(dict(release=role,entry_control=info["entry"],first_500ms_start_control=int(a[start,0]) if start is not None else None,
            terminal_slow_ms=int(hold),terminal_tilt_deg=a[-1,7],source=info["source"]))
    assert len({r["source"] for r in notes})==1
    for label in ("current_horizon","cached_entry"):
        a,q,_=data[label];ref,pos,_=data["bank"]
        np.testing.assert_array_equal(a[:,:2],ref[:,:2])
        metrics={"head_load_0.1BW":abs(a[:,3]-ref[:,3])>=.1,"left_load_0.1BW":abs(a[:,4]-ref[:,4])>=.1,
            "right_load_0.1BW":abs(a[:,5]-ref[:,5])>=.1,"height_2mm":abs(a[:,6]-ref[:,6])>=.002,
            "tilt_3deg":abs(a[:,7]-ref[:,7])>=3,"joint_0.04rad":abs(q[:,7:]-pos[:,7:]).max(1)>=.04}
        for name,mask in metrics.items():
            i=first_sustained(mask,5)
            events.append(dict(reference=label,signal=name,threshold_duration_ms=20,control=int(a[i,0]) if i is not None else None,
                ms_from_first_sample=i*4 if i is not None else None,physics_sample=int(a[i,1]) if i is not None else None))
    rows_to_file("natural-174-outcomes.csv",notes);rows_to_file("natural-174-divergence.csv",events)
    print(notes);print([(r["reference"],r["signal"],r["control"]) for r in events])
if __name__=="__main__":main()
