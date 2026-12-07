"""Separate actual attitude from the gravity observation at the six archived roll entries."""
import csv
import json
import numpy as np
import onnxruntime as ort
from compare_online_command_admission import STAGES
from compare_world216_entry import ROOT,verified


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    out=ROOT/"records/reports/standing-handoff-motion"
    rows=[]
    histories=[]
    for stage in STAGES:
        node=nodes[stage]
        file=verified(ROOT/node["collection"],node["collection_sha256"])
        col=json.loads(file.read_bytes())
        cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
        ref=cfg["models"]["trained-solved-load-roll"]
        model=ort.InferenceSession(str(verified(ROOT/ref["model"],ref["model_sha256"])),sess_options=opts,providers=["CPUExecutionProvider"])
        def infer(x):
            return model.run(None,{model.get_inputs()[0].name:x.reshape(1,-1)})[0].ravel()
        for role,branch in col["branches"].items():
            if "command_entry_worlds" not in branch:
                continue
            receipt,=(v for v in branch["boundaries"] if v["control"]==600)
            with np.load(verified(file.parent/role/receipt["file"],receipt["sha256"])) as z:
                obs=z["actor_input"][244].copy()
                original=z["raw"][244].copy()
                assert z["mode"][244]==3
            np.testing.assert_allclose(infer(obs),original,rtol=0,atol=3e-5)
            with np.load(verified(file.parent/role/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
                history=z["actor_input"][-20:,244,3:6].copy()
            geometry={}
            for block in branch["chunks"]:
                if block["last"]<580 or block["first"]>600:
                    continue
                with np.load(verified(file.parent/role/block["file"],block["sha256"])) as z:
                    for tick,q in zip(z["control"],z["qpos"][:,244,3:7]):
                        a,b,c,d=q.astype(float)
                        geometry[int(tick)]=np.array([-2*(b*d-a*c),-2*(c*d+a*b),2*(b*b+c*c)-1])
            gravity=geometry[600]
            past=np.stack([geometry[k] for k in range(580,600)])
            residual=history-past
            for i,tick in enumerate(range(580,600)):
                histories.append(dict(stage=stage,role=role,world=244,control=tick,
                                      **{f"observation_error_{axis}":residual[i,j] for j,axis in enumerate("xyz")}))
            np.testing.assert_allclose(np.linalg.norm(gravity),1,atol=1e-5)
            given=obs[3:6].copy()
            obs[3:6]=gravity
            angle=np.degrees(np.arccos(np.clip(gravity@given/np.linalg.norm(given),-1,1)))
            fields=dict(stage=stage,role=role,world=244,admitted=int(244 in branch["command_entry_worlds"]),
                        error_deg=angle,measured_norm=np.linalg.norm(given),
                        actual_head_yaw_output=original[7],geometric_gravity_head_yaw_output=infer(obs)[7])
            for i,axis in enumerate("xyz"):
                fields["observed_"+axis]=given[i];fields["geometric_"+axis]=gravity[i]
            previous_bias=residual.mean(axis=0)
            corrected=given-previous_bias
            obs[3:6]=corrected
            fields["prior_mean_corrected_error_deg"]=np.degrees(np.arccos(np.clip(gravity@corrected/np.linalg.norm(corrected),-1,1)))
            fields["prior_mean_corrected_head_output"]=infer(obs)[7]
            fields["prior_error_jitter_rms"]=np.sqrt(np.mean(np.sum((residual-previous_bias)**2,axis=1)))
            for j,axis in enumerate("xyz"):
                obs[3:6]=given
                obs[3+j]=gravity[j]
                fields["only_"+axis+"_geometric_head_output"]=infer(obs)[7]
            obs[3:6]=given
            obs[4]=np.median(history[:,1])
            fields["past_y_median"]=obs[4]
            fields["only_prior_y_median_head_output"]=infer(obs)[7]
            rows.append(fields)
    assert len(rows)==6
    with (out/"world-244-physical-gravity.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    with (out/"world-244-gravity-history.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=histories[0]);writer.writeheader();writer.writerows(histories)
    for r in rows:
        print(r["role"],r["admitted"],*[round(float(r[k]),4) for k in ("error_deg","actual_head_yaw_output","geometric_gravity_head_yaw_output","geometric_x","observed_x","geometric_y","observed_y")])

if __name__=="__main__":
    main()
