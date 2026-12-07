"""Build data-driven paths for the verified development snapshot using each measured pose and floor load."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/"records/reports/getup-measured-fork-plans"


def checksum(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def worker(world):
    from plan_measured_getup_path import plan
    from screen_getup_terminal_height_reserve import geometry
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_early_settled_dwell"]
    cfg_file=ROOT/node["protocol"]
    assert checksum(cfg_file)==node["protocol_sha256"]
    cfg=json.loads(cfg_file.read_bytes())
    source=FOLDER/"entry.npz"
    sig=dict(protocol=node["protocol_sha256"],entry=checksum(source),solver=checksum(Path(__file__).with_name("plan_measured_getup_path.py")))
    with np.load(source) as z:
        index=np.flatnonzero(z["world"]==world).item()
        pose=z["qpos"][index];loads=z["floor_load_bw"][index];mode=int(z["mode"][index])
    report=FOLDER/f"world-{world}.json";target=FOLDER/f"world-{world}.npz"
    if report.exists():
        details=json.loads(report.read_bytes())
        assert details["source"]==sig and (details["status"]!="planned" or details["path_sha256"]==checksum(target))
        return world,details["status"]
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    path,details=plan(model,cfg,pose,loads,mode)
    if path is not None:
        np.testing.assert_allclose(path[0],pose,atol=1e-7,rtol=0)
        np.savez_compressed(target,planned_qpos=path)
        details["path_sha256"]=checksum(target)
    details.update(source=sig,world=world,load_head_left_right_bw=loads.tolist())
    report.write_text(json.dumps(details,indent=2))
    return world,details["status"]


if __name__=="__main__":
    with np.load(FOLDER/"entry.npz") as z:worlds=z["world"].tolist()
    # Each CPU worker owns its MuJoCo data and numerical solver; the foreground GPU trial remains separate.
    with ProcessPoolExecutor(max_workers=3) as pool:
        for outcome in pool.map(worker,worlds):
            print(outcome,flush=True)
