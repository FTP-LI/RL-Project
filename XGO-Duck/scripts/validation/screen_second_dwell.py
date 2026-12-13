"""Pre-screen the second wait without changing simulation time or holding criteria."""
import csv
import json
import numpy as np
from check_getup_early_blend_timing import ROOT,checked

def main():
    rows=[]
    for name in ["early-blend","knee-history","knee-carry"]:
        stage="getup-standing-"+name
        node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
        src=checked(ROOT/node["collection"],node["collection_sha256"])
        meta=json.loads(src.read_bytes())
        adjustments=json.loads(checked(src.parent/"settled-leg-adjustment.json",meta["adjustment_sha256"]).read_bytes())
        role="first-support-a"
        chunk=next(p for p in meta["branches"][role]["chunks"] if p["first"]==301)
        with np.load(checked(src.parent/role/chunk["file"],chunk["sha256"])) as z:
            angular=np.abs(z["qvel"][:,:,np.array(meta["qpos_joint_addresses"])-1]).max(axis=-1)
        for w in sorted(set(x["world"] for x in adjustments)):
            seq=[x for x in adjustments if x["role"]==role and x["world"]==w and 347<=x["path_control"]<375]
            assert [p["path_control"] for p in seq]==list(range(347,375))
            nom=np.array([x["nominal_rad"] for x in seq])
            assert np.max(np.abs(nom-nom[-1]))<1e-7
            row=dict(stage=stage,world=w,first_possible=seq[5]["control"],trigger="",path_control="",skip_ms=0,peak_rad_s="",left_bw="",right_bw="")
            for x in seq[5:]:
                k=x["control"]
                assert k>=317
                if min(x["foot_load_bw"])>=.1 and angular[k-301,w]<=.10:
                    row.update(trigger=k,path_control=x["path_control"],skip_ms=(375-x["path_control"])*20,
                               peak_rad_s=angular[k-301,w],left_bw=x["foot_load_bw"][0],right_bw=x["foot_load_bw"][1])
                    break
            rows.append(row)
            if w in (176,223,677):print(name,w,row["trigger"],row["skip_ms"])
    assert len(rows)==27 and all(row["skip_ms"]>0 for row in rows if row["world"] in (176,677))
    folder=ROOT/"records/reports/getup-second-dwell"
    folder.mkdir(exist_ok=True)
    with (folder/"screen.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

if __name__=="__main__":main()
