"""Compare official walk references on the identical six published 0.20 m/s walking episodes."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from analyze_first_reference_step import load_run

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/getup-capture-step-training"
MODEL_DIR=ROOT/"artifacts/delivery/official"
HASHES={"runtime":("xgoduck_walk.onnx","57cdebf36e7fa23116270dec96f013a6a64511f37311d322443f5297bdc3d6db"),
        "simulation":("walk-simulation-reference.onnx","5eaae52c92df20139a779b4656e49ab824bb501fdd219e1241bcda91386fd75a")}


def main():
    models={};meta={}
    for label,(name,expected) in HASHES.items():
        path=MODEL_DIR/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        options=ort.SessionOptions();options.intra_op_num_threads=1
        models[label]=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        meta[label]=models[label].get_modelmeta().custom_metadata_map
    assert meta["runtime"]["joint_names"]==meta["simulation"]["joint_names"]
    home={k:np.fromstring(v["default_joint_pos"],sep=",",dtype=np.float32) for k,v in meta.items()}
    scale={k:float(v["action_scale"]) for k,v in meta.items()}
    rows=[]
    replay=ROOT/"records/experiments/reference-step-020/replay"
    for seed in (1001,1002,1003):
        _,data,_=load_run(replay,seed,"official",HASHES["runtime"][1])
        for env in range(2):
            use=data["active"][:,env].astype(bool)
            sensed=data["observations"][use,env]
            actions=data["actions"][use,env]
            errors=[];rms=[];largest=0.
            for x,observed in zip(sensed,actions):
                targets={}
                for label,network in models.items():
                    adapted=x.copy()
                    adapted[6:20]+=home["runtime"]-home[label]
                    adapted[34:48]=(x[34:48]*scale["runtime"]+home["runtime"]-home[label])/scale[label]
                    raw=network.run(None,{network.get_inputs()[0].name:adapted[None]})[0][0]
                    if label=="runtime":errors.append(float(np.max(abs(raw-observed))))
                    targets[label]=home[label]+scale[label]*raw
                difference=targets["simulation"]-targets["runtime"]
                rms.append(float(np.sqrt(np.mean(difference**2))))
                largest=max(largest,float(np.max(abs(difference))))
            assert max(errors)<3e-5
            rows.append(dict(seed=seed,initial=env,observations=len(sensed),runtime_output_max_error=max(errors),
                             target_rms_mean_rad=np.mean(rms),target_largest_difference_rad=largest))
    with (OUT/"walk-reference-contracts.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("home delta",np.max(abs(home["runtime"]-home["simulation"])),"scale",scale,"results",rows)


if __name__=="__main__":main()
