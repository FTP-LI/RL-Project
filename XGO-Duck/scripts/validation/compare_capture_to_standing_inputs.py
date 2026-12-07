"""Compare first recovery requests with the six archived standing starts in common joint coordinates."""
import csv,json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from analyze_first_reference_step import load_run
from compare_walk_reference_contracts import HASHES,MODEL_DIR,ROOT

OUT=ROOT/"records/reports/getup-official-capture-step"


def main():
    cfg=json.loads((ROOT/"configs/experiments/getup_dwell_timing.json").read_bytes())
    sim=np.array(cfg["policy_home"]["stand-and-base"],np.float32)
    opt=ort.SessionOptions();opt.intra_op_num_threads=1
    network=ort.InferenceSession(str(MODEL_DIR/HASHES["runtime"][0]),sess_options=opt,providers=["CPUExecutionProvider"])
    runtime=np.fromstring(network.get_modelmeta().custom_metadata_map["default_joint_pos"],sep=",",dtype=np.float32)
    names=cfg["walking"]["joint_names"]
    refs=[];labels=[]
    for seed in (1001,1002,1003):
        _,data,_=load_run(ROOT/"records/experiments/reference-step-020/replay",seed,"official",HASHES["runtime"][1])
        for env in (0,1):
            x=data["observations"][0,env].copy()
            x[6:20]+=runtime-sim;x[34:48]+=runtime-sim
            refs.append(x);labels.append((seed,env))
    refs=np.array(refs);rows=[]
    for folder in sorted(OUT.glob("seed-*-world-*")):
        with np.load(folder/"original-a-inference.npz") as z:
            if not len(z["observations"]):continue
            y=z["observations"][0]
        errors=y[None,6:20]-refs[:,6:20]
        nearest=np.argmin(np.sqrt(np.mean(errors**2,axis=1)))
        ref=refs[nearest];j=int(np.argmax(abs(errors[nearest])))
        history=y[34:48]-ref[34:48]
        rows.append(dict(world=int(folder.name.split("-")[-1]),reference_seed=labels[nearest][0],
                         reference_initial=labels[nearest][1],joint_position_rms_rad=float(np.sqrt(np.mean(errors[nearest]**2))),
                         largest_joint=names[j],largest_position_delta_rad=float(errors[nearest,j]),
                         previous_target_rms_rad=float(np.sqrt(np.mean(history**2))),
                         joint_speed_rms_rad_s=float(np.sqrt(np.mean((y[20:34]-ref[20:34])**2))),
                         gyro_difference_norm_rad_s=float(np.linalg.norm(y[:3]-ref[:3]))))
    with (OUT/"first-request-standing-distance.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":main()
