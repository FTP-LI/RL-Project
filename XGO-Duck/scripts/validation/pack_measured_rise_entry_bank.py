"""Build and verify a compact lossless readback containing the signal columns needed to score all training entries."""
import hashlib
import json
from pathlib import Path
import numpy as np

folder=Path(__file__).resolve().parents[2]/"records/reports/getup-portable-entry-bank"
protocol=json.loads((folder/"protocol.json").read_bytes())
samples=[];quats=[];ids=[];manifest=[]
for key,source in protocol["seeds"].items():
    for world in source["expected_worlds"]:
        seed=int(key);name=f"seed-{seed}/world-{world}"
        path=folder/(name+".npz");meta=json.loads((folder/(name+".json")).read_bytes())
        assert meta["source"]==source["source_collection_sha256"] and meta["samples"]==1880
        with np.load(path) as z:
            samples.append(z["measurements"]);quats.append(z["qpos"][:,3:7])
        ids.append((seed,world));manifest.append(dict(seed=seed,world=world,native_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
assert len(ids)==25 and len(set(ids))==25
seeds,worlds=zip(*ids)
bundle=folder/"physical-signals.npz"
np.savez_compressed(bundle,seed=seeds,world=worlds,measurements=samples,quaternion=quats)
with np.load(bundle) as z:
    np.testing.assert_array_equal(z["measurements"],samples)
    np.testing.assert_array_equal(z["quaternion"],quats)
(folder/"physical-signals.json").write_text(json.dumps(dict(sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
    columns=["control","physics_sample","total_bw","head_bw","left_bw","right_bw","height_m","tilt_deg","max_joint_tracking_error_rad"],
    quaternion_order="wxyz",native=manifest),indent=2))
print(len(ids),bundle.stat().st_size)
