"""Verify which trained or official network produced each archived active recovery request."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/getup-official-capture-step"


def main(available=False):
    cfg=json.loads((ROOT/"configs/experiments/getup_dwell_timing.json").read_bytes())
    sessions={}
    for key in ("stand-and-base","forward-official"):
        model=cfg["models"][key]
        path=ROOT/model["model"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==model["model_sha256"]
        options=ort.SessionOptions();options.intra_op_num_threads=1
        session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        metadata=session.get_modelmeta().custom_metadata_map
        assert metadata["joint_names"].split(",")==cfg["walking"]["joint_names"]
        np.testing.assert_allclose(np.fromstring(metadata["default_joint_pos"],sep=","),cfg["policy_home"][key],atol=1e-5,rtol=0)
        assert float(metadata["action_scale"])==1.
        sessions[key]=session
    rows=[]
    for seed,world in ((1262,47),(1262,133),(1262,109),(1263,174),(1263,406),(1263,121)):
        case=OUT/f"seed-{seed}-world-{world}"
        if available and not (case/"receipt.json").exists():continue
        receipt=json.loads((case/"receipt.json").read_bytes())
        for role,info in receipt["capture_request_by_role"].items():
            with np.load(case/(role+"-inference.npz")) as z:
                obs=z["observations"];actual=z["outputs"]
            assert len(obs)==info["requested_packets"]
            key="forward-official" if role=="official-forward-capture" else "stand-and-base"
            error=[];disagreement=[]
            for x,y in zip(obs,actual):
                assert x[48]==np.float32(.20) and not x[49:].any()
                estimates={k:s.run(None,{s.get_inputs()[0].name:x[None]})[0][0] for k,s in sessions.items()}
                np.testing.assert_allclose(estimates[key],y,atol=3e-5,rtol=1e-5)
                error.append(float(np.max(abs(estimates[key]-y))))
                disagreement.append(float(np.sqrt(np.mean((estimates["stand-and-base"]-estimates["forward-official"])**2))))
            if len(obs):
                if role=="original-a":common=obs[0].copy()
                else:np.testing.assert_array_equal(obs[0],common)
            rows.append(dict(seed=seed,world=world,role=role,model=key,packets=len(obs),
                             max_replay_error=max(error) if error else "",
                             first_same_input_model_rms=disagreement[0] if disagreement else ""))
    if not available:
        with (OUT/"network-readback.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--available",action="store_true");main(p.parse_args().available)
