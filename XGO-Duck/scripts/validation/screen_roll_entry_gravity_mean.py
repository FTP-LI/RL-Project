"""Check a causal three-sample gravity estimate at the recorded start of every online roll."""
import csv
import json
import numpy as np
import onnxruntime as ort
from compare_world216_entry import ROOT, verified
from roll_metrics import rotation


def angular_error(a,b):
    cos=(a*b).sum(axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    return np.degrees(np.arccos(np.clip(cos,-1,1)))


def main():
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["online_route_with_entry_receipts"]
    path=verified(ROOT/n["collection"],n["collection_sha256"])
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    ref=cfg["models"]["trained-solved-load-roll"];opts=ort.SessionOptions();opts.intra_op_num_threads=1
    net=ort.InferenceSession(str(verified(ROOT/ref["model"],ref["model_sha256"])),sess_options=opts,providers=["CPUExecutionProvider"])
    rows=[]
    for arm,branch in json.loads(path.read_bytes())["branches"].items():
        sub=path.parent/arm
        boundary=next(v for v in branch["boundaries"] if v["control"]==600)
        with np.load(verified(sub/boundary["file"],boundary["sha256"])) as z:
            ids=np.flatnonzero(z["mode"]==3)
            x=z["actor_input"][ids];raw=z["raw"][ids]
        with np.load(verified(sub/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
            history=z["actor_input"][-2:,ids,3:6]
        part=next(c for c in branch["chunks"] if c["last"]==600)
        with np.load(verified(sub/part["file"],part["sha256"])) as z:
            assert z["control"][-1]==600
            gravity=-rotation(z["quaternion"][-1,ids])[:,2,:]
        mixed=x.copy()
        mixed[:,3:6]=(x[:,3:6]+history.sum(axis=0))/3
        # Preserve the current vector magnitude; only the measured direction is smoothed.
        mixed[:,3:6]*=(np.linalg.norm(x[:,3:6],axis=1)/np.linalg.norm(mixed[:,3:6],axis=1))[:,None]
        predicted=np.concatenate([net.run(None,{net.get_inputs()[0].name:v[None]})[0].reshape(1,-1) for v in mixed])
        first=angular_error(x[:,3:6],gravity);smooth=angular_error(mixed[:,3:6],gravity)
        for i,w in enumerate(ids):
            rows.append(dict(role=arm,world=w,raw_error_deg=first[i],smoothed_error_deg=smooth[i],
                original_head_yaw_rad=raw[i,7],smoothed_head_yaw_rad=predicted[i,7],
                max_action_change_rad=np.max(np.abs(predicted[i]-raw[i]))))
        print(arm,len(ids),np.median(first),np.median(smooth),np.sum(first>smooth),next(r for r in rows if r["role"]==arm and r["world"]==244))
    with (ROOT/"records/reports/standing-handoff-motion/roll-entry-gravity-screen.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
