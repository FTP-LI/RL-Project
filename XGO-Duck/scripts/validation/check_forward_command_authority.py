"""At archived active sensor frames, vary only the forward command fed to the same official network."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/"records/reports/getup-moving-edge-capture"


def main():
    cfg=json.loads((ROOT/"configs/experiments/getup_dwell_timing.json").read_bytes())
    ref=cfg["models"]["forward-official"];path=ROOT/ref["model"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ref["model_sha256"]
    options=ort.SessionOptions();options.intra_op_num_threads=1
    net=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
    name=net.get_inputs()[0].name
    rows=[]
    for p in sorted(FOLDER.glob("seed-*/moving-front-preview-inference.npz")):
        with np.load(p) as trace:x=trace["observations"];y=trace["outputs"]
        for i,(sample,recorded) in enumerate(zip(x,y)):
            assert sample[48]==np.float32(.20) and not sample[49:].any()
            pred=net.run(None,{name:sample[None]})[0][0]
            np.testing.assert_allclose(pred,recorded,atol=5e-6,rtol=0)
            z=sample.copy();z[48]=0
            zero=net.run(None,{name:z[None]})[0][0]
            diff=pred-zero;j=int(np.argmax(abs(diff)))
            rows.append(dict(case=p.parent.name,packet=i+1,
                zero_vs_forward_rms_rad=float(np.linalg.norm(diff)/np.sqrt(len(diff))),
                largest_joint=cfg["walking"]["joint_names"][j],forward_minus_zero_rad=float(diff[j])))
    with (FOLDER/"same-input-forward-command.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(len(rows),[r for r in rows if r["packet"]==1])


if __name__=="__main__":main()
