"""Replay roll-inference packets and replace one observed input group at a time."""
import csv
from pathlib import Path
import numpy as np
import onnxruntime as ort
from review_nominal_skill_composition_handoff import read, sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/measured-rise-live-planning-route"

def main():
    live=ROOT/"records/evaluations/measured-rise-live-planning-route"
    old=(ROOT/read(ROOT/"project.json")["goal_execution"]["neck_contact_full_route"]["collection"]).parent
    with (OUT/"forward-missed-worlds.csv").open() as f:
        worlds=[int(r["world"]) for r in csv.DictReader(f) if int(r["entered_roll"])]
    signals={};models=set()
    for label,folder,role in (("current",live,"selected-first"),("previous_a",old,"selected-first"),("previous_b",old,"selected-repeat")):
        ledger=read(folder/"collection.json");cfg=read(folder/"protocol.json",ledger["protocol_sha256"])
        k=cfg["composition"]["roll_start_control"]
        packet=next(b for b in ledger["branches"][role]["boundaries"] if b["control"]==k)
        p=folder/role/packet["file"];assert sha(p)==packet["sha256"]
        model=cfg["models"][cfg["cross_comparison"]["roll_by_role"][role]]
        models.add((model["model"],model["model_sha256"]))
        with np.load(p) as z:signals[label]=(z["actor_input"][worlds],z["raw"][worlds])
    assert len(models)==1
    path,digest=models.pop();assert sha(ROOT/path)==digest
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    actor=ort.InferenceSession(str(ROOT/path),opts,providers=["CPUExecutionProvider"])
    def run(x):
        return np.vstack([actor.run(None,{actor.get_inputs()[0].name:row[None]})[0][0] for row in x])
    for x,raw in signals.values():np.testing.assert_allclose(run(x),raw,atol=2e-5,rtol=1e-5)
    groups={"gyro":slice(0,3),"gravity":slice(3,6),"positions":slice(6,20),"velocities":slice(20,34),
        "history":slice(34,48),"commands":slice(48,61)}
    x,now=signals["current"]
    rows=[]
    for label in ("previous_a","previous_b"):
        ref,ref_raw=signals[label]
        for name,ix in groups.items():
            changed=x.copy();changed[:,ix]=ref[:,ix];counter=run(changed)
            for j,w in enumerate(worlds):
                dist=lambda a,b:float(np.sqrt(np.mean((a-b)**2)))
                original=dist(now[j],ref_raw[j]);remaining=dist(counter[j],ref_raw[j])
                rows.append(dict(world=w,comparison=label,input_group=name,max_input_change=float(abs(x[j,ix]-ref[j,ix]).max()),
                    original_raw_rms=original,remaining_raw_rms=remaining,reduction_fraction=1-remaining/original))
    with (OUT/"roll-input-replay.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    for w in worlds:
        print(w,[(r["input_group"],round(r["reduction_fraction"],3)) for label in ("previous_a","previous_b")
            for r in [max((v for v in rows if v["world"]==w and v["comparison"]==label),key=lambda r:r["reduction_fraction"])]])
if __name__=="__main__":
    main()
