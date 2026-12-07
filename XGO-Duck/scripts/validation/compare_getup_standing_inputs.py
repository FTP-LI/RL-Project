"""Compare early standing-policy joint observations to its successful scheduled entries."""
import argparse
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT, checked, write_rows


def main(stage):
    report=ROOT/"records/reports"/stage.replace("_","-")
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage]
    file=checked(ROOT/node["collection"],node["collection_sha256"])
    run=json.loads(file.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    role=cfg["standing_pair"]["roles"][-1]
    branch=run["branches"][role]
    with (report/"world-results.csv").open() as stream:
        completed=[int(r["world"]) for r in csv.DictReader(stream) if r["role"]==role and r["complete"]=="1"]
    if stage=="getup_rearward_reserve":
        source=report/"upright-windows.csv"
        field="first_two_sample_entry"
    else:
        source=report/"actual-target-change.csv"
        field="first_ready"
    with source.open() as stream:
        entries={int(r["world"]):int(r[field]) for r in csv.DictReader(stream) if r[field]}
    # Each successful world contributes exactly one normal standing-policy entry.
    with np.load(checked(file.parent/role/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
        observation=z["actor_input"]
        mode=z["mode"]
    assert np.all(mode[450,completed]==1)
    reference=observation[450,completed,6:20]
    median=np.median(reference,axis=0)
    low,high=np.percentile(reference,[5,95],axis=0)
    offset=np.subtract(cfg["environment"]["model_home"],cfg["policy_home"]["stand-and-base"])
    rows=[]
    for w,k in entries.items():
        assert mode[k-100,w]==0
        current=observation[k-100,w,6:20]+offset
        for j,name in enumerate(cfg["walking"]["joint_names"]):
            excess=max(0.,low[j]-current[j],current[j]-high[j])
            rows.append(dict(world=w,control=k,joint=name,observation_rad=current[j],
                successful_reference_count=len(completed),normal_entry_control=550,median_rad=median[j],
                p05_rad=low[j],p95_rad=high[j],outside_central90_rad=excess))
    if rows:
        write_rows(report/"standing-input-range.csv",rows)
    for w in (223,428):
        sub=sorted((r for r in rows if r["world"]==w),key=lambda r:-r["outside_central90_rad"])
        print(w,[(r["joint"],round(r["outside_central90_rad"],3)) for r in sub[:3]])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["getup_rearward_reserve","getup_upright_transfer"])
    main(parser.parse_args().stage)
