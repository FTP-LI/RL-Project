"""CPU-only reproducibility and timing check on saved pivot geometry. No simulation steps."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import mujoco
from getup_pivot_reuse import RepeatedGeometry,audit
from check_getup_early_blend_timing import ROOT,checked
from check_getup_planted_shift import Scene,configured,solve_posture

def main():
    stage="getup-standing-early-blend"
    key=stage.replace("-","_")
    proof=audit(stage)
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][key]
    spec=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    src=spec["disk_entry_source"]
    path=checked(ROOT/src["collection"],src["sha256"])
    old=json.loads(path.read_bytes())
    part=next(p for p in old["branches"]["selected-first"]["chunks"] if p["first"]<=175<=p["last"])
    with np.load(checked(path.parent/"selected-first"/part["file"],part["sha256"])) as trace:
        q=trace["qpos"][175-part["first"]].astype(float)
    model=Scene(configured(spec).scene,device="cpu").compile()
    addr=[model.jnt_qposadr[model.joint("robot/"+name).id] for name in spec["walking"]["joint_names"]]
    normal=np.array(spec["left_hip"]["pivot"]["sole_normal_local"])
    solver=RepeatedGeometry(solve_posture)
    rows=[]
    for w in (419,428):
        ref=q[w].copy()
        def run():
            return solver(model,mujoco.MjData(model),ref,addr,normal,pivot=True,full_range=True,generate_path=True)
        begin=perf_counter()
        once=run()
        elapsed=perf_counter()-begin
        begin=perf_counter()
        again=run()
        reused=perf_counter()-begin
        np.testing.assert_array_equal(once[3],again[3])
        assert once[0]==again[0] and once[2]==again[2]
        expected=ROOT/spec["record"]/"first-support-a/pivot-journal"/f"pivot-path-{w}.npz"
        with np.load(expected) as z:
            delta=np.max(abs(z["physical_qpos"]-again[3]))
        rows.append(dict(world=w,solve_s=elapsed,reuse_s=reused,archive_max_abs_delta=float(delta)))
        print(rows[-1],flush=True)
    assert solver.hits==solver.misses==2
    out=ROOT/"records/reports/getup-standing-knee-history/geometry-check.json"
    out.write_text(json.dumps(dict(prior_branches=proof,measurement=rows),indent=2))

if __name__=="__main__":main()
