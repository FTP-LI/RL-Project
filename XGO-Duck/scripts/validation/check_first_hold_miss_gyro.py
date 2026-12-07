"""Extract the angular-speed axes at the first failed hold sample, with pre-event frames."""
import argparse
import csv
import json
import numpy as np
from check_final_standing_components import ROOT,verified


def main(stage):
    out=ROOT/"records/reports"/stage
    cfg_node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=verified(ROOT/cfg_node["collection"],cfg_node["collection_sha256"])
    run=json.loads(src.read_bytes());rows=[]
    with (out/"terminal-components.csv").open() as f:events=list(csv.DictReader(f))
    for role in run["branches"]:
        selected=[e for e in events if e["role"]==role and int(e["world"]) in (176,223,677) and e["first_failed_step"]]
        if not selected:continue
        tr={}
        for chunk in run["branches"][role]["chunks"]:
            if chunk["last"]<385 or chunk["first"]>411:continue
            with np.load(verified(src.parent/role/chunk["file"],chunk["sha256"])) as z:
                # Select only the diagnostic window before decoding compressed arrays.
                take=(z["control"]>=385)&(z["control"]<=411)
                ids=[int(e["world"]) for e in selected]
                for k,physical in zip(z["control"][take],z["angular_velocity"][take][:,ids]):
                    tr[k]=physical
        for j,e in enumerate(selected):
            k0=int(e["first_failed_step"])
            for k in range(k0-10,k0+3):
                if k not in tr:continue
                omega=tr[k][j]
                rows.append(dict(role=role,world=e["world"],step=k,ms=(k-k0)*20,
                    roll_rad_s=omega[0],pitch_rad_s=omega[1],yaw_rad_s=omega[2],
                    speed_rad_s=np.linalg.norm(omega),largest_axis=("roll","pitch","yaw")[np.abs(omega).argmax()]))
    with (out/"first-miss-gyro.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for e in rows:
        if e["ms"]==0:print(e["role"],e["world"],e["step"],e["largest_axis"],e["roll_rad_s"],e["pitch_rad_s"],e["yaw_rad_s"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");main(p.parse_args().stage)
