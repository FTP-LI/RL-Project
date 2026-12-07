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


def main(available=False,runtime=False,zero_speed=False):
    folder=OUT.with_name("getup-runtime-capture-step") if runtime else OUT
    if zero_speed:folder=OUT.with_name("getup-walk-zero-request")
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
    if runtime:
        from getup_runtime_forward_reference import RuntimeForwardReference
        interface=RuntimeForwardReference(cfg["walking"]["joint_names"],cfg["policy_home"]["stand-and-base"])
        runtime_net=interface.network
        recorded_home=np.fromstring(runtime_net.get_modelmeta().custom_metadata_map["default_joint_pos"],sep=",",dtype=np.float32)
        common_home=np.array(cfg["policy_home"]["stand-and-base"],dtype=np.float32)
    rows=[]
    for seed,world in ((1262,47),(1262,133),(1262,109),(1263,174),(1263,406),(1263,121)):
        case=folder/f"seed-{seed}-world-{world}"
        if available and not (case/"receipt.json").exists():continue
        receipt=json.loads((case/"receipt.json").read_bytes())
        for role,info in receipt["capture_request_by_role"].items():
            with np.load(case/(role+"-inference.npz")) as z:
                obs=z["observations"];actual=z["outputs"]
            assert len(obs)==info["requested_packets"]
            key="forward-official" if role=="official-forward-capture" else "stand-and-base"
            if runtime:key="runtime-forward" if role=="runtime-forward-capture" else "forward-official"
            if zero_speed:key="forward-official"
            error=[];disagreement=[]
            for x,y in zip(obs,actual):
                assert x[48]==np.float32(0. if zero_speed and role=="zero-speed-walk" else .20) and not x[49:].any()
                estimates={k:s.run(None,{s.get_inputs()[0].name:x[None]})[0][0] for k,s in sessions.items()}
                if runtime:
                    adapted=x.copy()
                    adapted[6:20]=(x[6:20]+common_home)-recorded_home
                    adapted[34:48]=(x[34:48]+common_home)-recorded_home
                    raw=runtime_net.run(None,{runtime_net.get_inputs()[0].name:adapted[None]})[0][0]
                    estimates["runtime-forward"]=(raw+recorded_home)-common_home
                np.testing.assert_allclose(estimates[key],y,atol=3e-5,rtol=1e-5)
                error.append(float(np.max(abs(estimates[key]-y))))
                disagreement.append(float(np.sqrt(np.mean((estimates["runtime-forward" if runtime else "stand-and-base"]-estimates["forward-official"])**2))))
            if len(obs):
                if role=="original-a":common=obs[0].copy()
                elif zero_speed:np.testing.assert_array_equal(np.delete(obs[0],48),np.delete(common,48))
                else:np.testing.assert_array_equal(obs[0],common)
            rows.append(dict(seed=seed,world=world,role=role,model=key,packets=len(obs),
                             max_replay_error=max(error) if error else "",
                             first_same_input_model_rms=disagreement[0] if disagreement else ""))
    if not available:
        with (folder/"network-readback.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--available",action="store_true");p.add_argument("--runtime",action="store_true")
    p.add_argument("--zero-speed",action="store_true")
    args=p.parse_args();main(args.available,args.runtime,args.zero_speed)
