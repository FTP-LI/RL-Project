"""Read back the actual first roll commands using both known ONNX files."""
import csv
import json
import numpy as np
import onnxruntime as ort
from compare_online_command_admission import STAGES
from compare_world216_entry import ROOT, verified


def main():
    nodes = json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    options=ort.SessionOptions()
    options.intra_op_num_threads=1; options.inter_op_num_threads=1
    cache={}; rows=[]; inputs={}; swaps=[]
    for stage in STAGES:
        n=nodes[stage]
        cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
        path=verified(ROOT/n["collection"],n["collection_sha256"])
        raw=json.loads(path.read_bytes())
        for role,branch in raw["branches"].items():
            if "command_entry_worlds" not in branch:
                continue
            first=next(b for b in branch["boundaries"] if b["control"]==600)
            with np.load(verified(path.parent/role/first["file"],first["sha256"])) as z:
                ids=np.flatnonzero(z["mode"]==3)
                x=z["actor_input"][ids];actual=z["raw"][ids]
            for slot in ("official-forward-roll","trained-solved-load-roll"):
                ref=cfg["models"][slot];sha=ref["model_sha256"]
                if sha not in cache:
                    cache[sha]=ort.InferenceSession(str(verified(ROOT/ref["model"],sha)),sess_options=options,providers=["CPUExecutionProvider"])
                session=cache[sha]
                name=session.get_inputs()[0].name
                predicted=np.concatenate([session.run(None,{name:one[None]})[0].reshape(1,-1) for one in x])
                error=abs(predicted-actual).max(axis=1)
                if slot=="trained-solved-load-roll":
                    inputs[(stage,role)]=x[np.flatnonzero(ids==244).item()].copy()
                    trained=session
                i=int(np.flatnonzero(ids==244).item())
                rows.append(dict(stage=stage,role=role,declared_slot=cfg["cross_comparison"]["roll_by_role"][role],tested_slot=slot,
                   sha256=sha,worlds=len(ids),matching_within_0_00003=int((error<3e-5).sum()),max_error=float(error.max()),
                   world244_max_error=float(error[i]),world244_head_yaw_raw=float(actual[i,7]),world244_head_yaw_replay=float(predicted[i,7])))
    # Change only one input group, starting from each latest recorded observation.
    slices={"gyro":slice(0,3),"gravity":slice(3,6),"joint_angles":slice(6,20),
            "joint_velocities":slice(20,34),"prior_action":slice(34,48),"commands_and_tail":slice(48,61)}
    infer=lambda obs: trained.run(None,{trained.get_inputs()[0].name:obs[None]})[0].ravel()
    for role in ("selected-first","selected-repeat"):
        online=inputs[(STAGES[-1],role)]
        for stage in STAGES[:-1]:
            earlier=inputs[(stage,role)]
            for group,part in slices.items():
                mixed=online.copy();mixed[part]=earlier[part]
                swaps.append(dict(role=role,donor=stage,group=group,input_max_difference=float(abs(earlier[part]-online[part]).max()),
                    online_head_yaw_rad=float(infer(online)[7]),earlier_head_yaw_rad=float(infer(earlier)[7]),
                    replaced_head_yaw_rad=float(infer(mixed)[7])))
    with (ROOT/"records/reports/standing-handoff-motion/world-244-input-swap.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=swaps[0]);w.writeheader();w.writerows(swaps)
    file=ROOT/"records/reports/standing-handoff-motion/roll-policy-readback.csv"
    with file.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:
        print(r["stage"],r["role"],r["tested_slot"],r["matching_within_0_00003"],r["worlds"],r["world244_max_error"])


if __name__=="__main__":
    main()
