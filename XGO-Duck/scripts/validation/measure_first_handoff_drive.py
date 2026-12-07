"""Read back the first standing target and compare its direction with the measured joint movement."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def verified(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest


def main():
    report=Path("records/reports/getup-blend-end-tilt")
    plans=("getup-pitch-hold-development","getup-first-pitch-packet","getup-blend-end-tilt")
    rows=[]
    for name in plans:
        folder=Path("records/evaluations")/name
        col=json.loads((folder/"collection.json").read_bytes())
        assert col["status"]=="collected"
        cfg=json.loads((folder/"protocol.json").read_bytes())
        log=folder/"standing-transfer.json"
        verified(log,col["standing_transfer_sha256"])
        entries=json.loads(log.read_bytes())
        addr=np.array(col["qpos_joint_addresses"])-1
        with (Path("records/reports")/name/"world-results.csv").open() as f:
            score={(r["role"],int(r["world"])):int(r["complete"]) for r in csv.DictReader(f)}
        for role,branch in col["branches"].items():
            # The first pitch experiments can add another correction to the same target in their candidate branch.
            # Select untouched repetitions throughout and add only the latest candidate, whose change is timing alone.
            if role not in ("first-support-a","first-support-b","blend-end-tilt"):
                continue
            firsts=[r for r in entries if r["role"]==role and r["control"]==r["first"] and
                    (role=="first-support-a" or r["control"]>col["late_control"])]
            store=folder/role/"pre-roll-standing.npz";verified(store,branch["standing_sha256"])
            with np.load(store) as z:actual=z["actual_target"]
            cache={}
            def state(k,w):
                block=next(p for p in branch["chunks"] if p["first"]<=k<=p["last"])
                file=folder/role/block["file"]
                if file not in cache:
                    verified(file,block["sha256"])
                    with np.load(file) as z:cache[file]=(z["qvel"],z["angular_velocity"],z["control"])
                vel,angular,ticks=cache[file]
                at=k-block["first"];assert ticks[at]==k
                return vel[at,w,addr],float(np.linalg.norm(angular[at,w]))
            for r in firsts:
                w,k=r["world"],r["control"]
                send=actual[k-100,w]
                np.testing.assert_allclose(send,r["actual"],atol=3e-5,rtol=0)
                delta=send-np.array(r["original_target"])
                qdot,omega=state(k,w)
                work=delta*qdot
                peak=int(np.argmax(abs(work)))
                rows.append(dict(stage=name,role=role,world=w,control=k,complete=score[role,w],
                    target_increment_rad=np.max(abs(delta)),directional_sum_rad2_s=work.sum(),
                    peak_directional_joint=cfg["walking"]["joint_names"][peak],
                    peak_joint_term=work[peak],speed_before_rad_s=omega,
                    observed_speed_next_rad_s=state(k+1,w)[1],observed_speed_after_blend_rad_s=state(k+25,w)[1]))
    with (report/"first-target-direction.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for status in (0,1):
        items=[r for r in rows if r["complete"]==status]
        print(status,len(items),sum(r["directional_sum_rad2_s"]>0 for r in items))


if __name__=="__main__":main()
