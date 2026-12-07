"""Read the actual guard frame or route outcomes and verify each captured entry snapshot."""
from pathlib import Path
import json
import csv
import numpy as np
from compare_world216_entry import ROOT,verified


def main(stage="online_route_with_entry_receipts"):
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage]
    file=verified(ROOT/node["collection"],node["collection_sha256"]);src=file.parent
    cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    run=json.loads(file.read_bytes());out=ROOT/"records/reports"/stage.replace("_","-")
    limit=cfg["roll_route"]["roll"]["criteria"]["head_penetration_max_m"]
    result=dict(status=run["status"],reason=run.get("reason"),learning_updates=run["learning_updates"],seed=cfg["environment"]["seed"],snapshots={},branches={},trigger=[])
    for role,b in run["branches"].items():
        result["branches"][role]=dict(controls=b["controls"],last_stored=b["chunks"][-1]["last"] if b["chunks"] else None,
            command_admission=b.get("command_admission"),reason=b.get("reason"))
        sidecar=src/role/"entry-file.json"
        snapshot_sha=b.get("full_snapshot_sha256")
        if sidecar.exists():
            value=json.loads(sidecar.read_bytes())
            assert not snapshot_sha or snapshot_sha==value["sha256"]
            snapshot_sha=value["sha256"]
        if snapshot_sha:
            verified(src/role/"roll-entry-state.pt",snapshot_sha)
            receipt=json.loads((src/role/"roll-snapshot.json").read_bytes())
            assert receipt["physical"]["counters"]==[600,3000]
            result["snapshots"][role]=dict(**receipt,file_sha256=snapshot_sha)
    for fn in sorted((src/"protected-frames").glob("*.npz")):
        with np.load(fn) as z:
            step=z["control"].item();assert z["limit_m"]==limit and z["active"].all()
            depth=z["head_penetration_m"];assert np.all(depth>limit)
            for i,w in enumerate(z["world"]):
                result["trigger"].append(dict(step=step,world=int(w),penetration_mm=1000*float(depth[i]),
                    height_m=float(z["height"][i]),head_contact=int(z["head_contact"][i]),feet=z["foot_contact"][i].astype(int).tolist(),
                    omega_rad_s=float(np.linalg.norm(z["angular_velocity"][i]))))
    if "head-penetration-exceeded" in str(run.get("reason")):
        assert result["trigger"] and all(str(t["step"]) in run["reason"] for t in result["trigger"])
    if "result" in node:
        raw=json.loads(verified(ROOT/node["result"],node["result_sha256"]).read_bytes())
        result["scores"]={r:{k:row[k] for k in ("controls","passed_development_gate","command_admission") if k in row} for r,row in raw["results"].items()}
    (out/"observed-route.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
