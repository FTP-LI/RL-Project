"""Use pose and contact forces sampled together after the first native solve of two independent training replays."""
import argparse
import json

import numpy as np
from plan_measured_getup_path import plan
from screen_getup_terminal_height_reserve import ROOT,checked,geometry


def main(seed):
    r=ROOT/"records/reports"
    source=r/"getup-training-floor-entry-dynamics"
    stem=f"seed-{seed}-original"
    with np.load(source/(stem+".npz")) as z:
        pose=z["qpos"][0]
    rows=np.genfromtxt(source/(stem+".csv"),names=True,delimiter=",")
    sample=rows[0]
    assert sample["control"]==175 and sample["physics_step"]==1
    loads=np.array([sample[k] for k in ("head_bw","left_bw","right_bw")])
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_dwell_timing"]
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    path,details=plan(model,cfg,pose,loads,0)
    out=r/"getup-measured-path-preflight"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/f"seed-{seed}-input.npz",pose=pose,head_left_right_bw=loads)
    if path is not None:
        np.testing.assert_allclose(path[0],pose,atol=1e-7,rtol=0)
        np.savez_compressed(out/f"seed-{seed}-path.npz",planned_qpos=path)
    details.update(seed=seed,source_control=175,physics_step=1,loads_bw=loads.tolist(),hardware_io=False)
    (out/f"seed-{seed}.json").write_text(json.dumps(details,indent=2))
    print(details,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=(1262,1263))
    main(p.parse_args().seed)
