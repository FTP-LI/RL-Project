"""Report which joint requests exceed the physical per-packet limit around actor handoff."""
import csv,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/getup-native-stand-transfer"
CASES=((1262,47),(1263,174),(1262,133),(1263,406),(1262,109),(1263,121))

def save(name,rows):
    with (OUT/name).open("w",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0]);out.writeheader();out.writerows(rows)

def main():
    limits=np.asarray(json.loads((ROOT/"configs/experiments/getup_dwell_timing.json").read_bytes())["environment"]["joint_limits"])
    results=[];joint_rows=[];history=[]
    for seed,w in CASES:
        folder=OUT/f"seed-{seed}-world-{w}"
        rec=json.loads((folder/"receipt.json").read_bytes())
        capture=json.loads((ROOT/"records/reports/getup-knee-capacity-training"/folder.name/"entry.json").read_bytes())
        assert rec["entry"]==capture["entry_proof"]
        with np.load(folder/"transfer.npz") as z:
            ks=z["control"];alpha=z["alpha"];prev=z["previous"];path=z["path_requested"];before=z["pre_blend"]
            actor=z["actor_destination"];desired=z["desired"];actual=z["delivered"];angles=z["actual_angle"]
            forces=z["loads"];joints=list(z["joints"]);a=z["measurements"];qs=z["qpos"]
        active=np.flatnonzero(alpha>0)
        assert rec["standing_control"]==(int(ks[active[0]]) if len(active) else None)
        q=qs[:,3:7].astype(float);q/=np.linalg.norm(q,axis=1,keepdims=True)
        speed=np.r_[np.inf,2*np.arccos(np.clip(abs((q[1:]*q[:-1]).sum(1)),0,1))/.004]
        good=(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)&(speed<=1)
        bad=np.flatnonzero(~good);ending=4*(len(good)-1-bad[-1])
        clamped=lambda x:np.clip(x,limits[:,0],limits[:,1])
        path_error=abs(clamped(path)-prev);actual_delta=clamped(desired)-prev
        np.testing.assert_allclose(prev+np.clip(actual_delta,-.04,.04),actual,atol=2e-5,rtol=0)
        report=dict(seed=seed,world=w,first_actor=rec["standing_control"],ending_slow_ms=int(ending),strict_samples=len(a),
            first_three_saturated_knee=None,max_actor_minus_path_rad=None)
        if len(active):
            anchor=ks[active[0]];start=(ks>=anchor)&(ks<anchor+20);prior=(ks>=anchor-20)&(ks<anchor)
            knees=[joints.index(n) for n in ("left_knee","right_knee")]
            sat=np.abs(actual_delta[:,knees])>.04003
            onset=[]
            for j in range(2):
                h=np.flatnonzero(np.convolve(sat[start,j].astype(int),np.ones(3,int),"valid")==3)
                if len(h):onset.append(int(ks[start][h[0]]))
            report["first_three_saturated_knee"]=min(onset) if onset else None
            report["max_actor_minus_path_rad"]=float(np.max(abs(actor[start]-before[start])))
            for j,n in enumerate(joints):
                joint_rows.append(dict(seed=seed,world=w,joint=n,prior_path_saturated=int((path_error[prior,j]>.04003).sum()),
                    post_path_saturated=int((path_error[start,j]>.04003).sum()),
                    post_blended_saturated=int((abs(actual_delta[start,j])>.04003).sum()),post_samples=int(start.sum()),
                    first_raw_actor_gap=float(actor[active[0],j]-before[active[0],j]),
                    median_abs_tracking_rad=float(np.median(abs(actual[start,j]-angles[start,j])))))
            for i in np.flatnonzero(start):
                for j in knees:
                    history.append(dict(seed=seed,world=w,ms=int(20*(ks[i]-anchor)),joint=joints[j],blend=alpha[i],
                        head_bw=forces[i,0],left_bw=forces[i,1],right_bw=forces[i,2],path=before[i,j],
                        actor=actor[i,j],requested=desired[i,j],previous=prev[i,j],delivered=actual[i,j],angle=angles[i,j]))
        results.append(report)
    save("outcomes.csv",results);save("joint-saturation.csv",joint_rows);save("knee-first-400ms.csv",history)
    print(results)
if __name__=="__main__":main()
