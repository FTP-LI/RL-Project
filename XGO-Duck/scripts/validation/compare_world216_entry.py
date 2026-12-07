"""Compare roll-entry commands and the first distinct contact of world 216."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "records/reports/live-first-support-full-route"
STAGES = ("getup_guidance_full_route", "neck_contact_full_route", "live_first_support_full_route")


def verified(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    return path


def main():
    nodes = json.loads((ROOT / "project.json").read_bytes())["goal_execution"]
    packets = {}
    pre_roll = {}
    for stage in STAGES:
        node = nodes[stage]
        src = verified(ROOT / node["collection"], node["collection_sha256"])
        for role, branch in json.loads(src.read_bytes())["branches"].items():
            path = src.parent / role / "pre-roll-standing.npz"
            verified(path, branch["standing_sha256"])
            with np.load(path) as z:
                pre_roll[stage,role] = z["actual_target"][:,216].copy()
            for tick in (100,550,600):
                receipt, = (r for r in branch["boundaries"] if r["control"] == tick)
                with np.load(verified(src.parent / role / receipt["file"], receipt["sha256"])) as z:
                    packet = {key: z[key][216] for key in ("actor_input","previous_target","actual_target","raw")}
                    packet["motor"] = z["motor"][:,216]
                    packets[stage, role, tick] = packet
    live_target = pre_roll.pop((STAGES[-1],"selected-first"))
    names = json.loads((ROOT / nodes[STAGES[-1]]["protocol"]).read_bytes())["walking"]["joint_names"]
    assert live_target.shape == (500,len(names))
    # A common signed departure puts this joint outside all four reference values.
    differences = np.stack([live_target-ref for ref in pre_roll.values()])
    separation = np.maximum(differences.min(axis=0), (-differences).min(axis=0))
    with (REPORT/"world216-target-onset.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("threshold_rad","consecutive_controls","first_control","joint","current_target_rad","reference_min_rad","reference_max_rad"))
        for threshold in (.005,.01,.02,.05):
            mask=separation>threshold
            indices,joints=np.where(mask[:-2] & mask[1:-1] & mask[2:])
            if not len(indices):continue
            first=int(indices[0])
            for joint in joints[indices==first]:
                ref=[v[first,joint] for v in pre_roll.values()]
                writer.writerow((threshold,3,first+100,names[joint],live_target[first,joint],min(ref),max(ref)))
    rows = []
    for (stage, role, tick), other in packets.items():
        if stage == STAGES[-1]:
            continue
        for key, value in packets[STAGES[-1],"selected-first",tick].items():
            delta = abs(value-other[key])
            rows.append((stage,role,tick,key,float(delta.max()),int(np.argmax(delta) % delta.shape[-1])))
    with (REPORT/"world216-entry.csv").open("w", newline="") as f:
        w=csv.writer(f);w.writerow(("reference","repeat","control","field","max_abs_difference","feature_index"));w.writerows(rows)
    with (REPORT/"world216-trace.csv").open() as f:
        trace=list(csv.DictReader(f))
    for tick in range(600,710):
        at=[r for r in trace if int(r["control"])==tick]
        flags=lambda r:tuple(int(r[k]) for k in ("left_contact","right_contact","head_contact"))
        current, = [flags(r) for r in at if r["stage"]==STAGES[-1]]
        references={flags(r) for r in at if r["stage"]!=STAGES[-1]}
        if current not in references:
            print("First contact pattern absent in all four references:",tick,current,sorted(references));break
    print([r for r in rows if r[3]=="actual_target"])


if __name__ == "__main__":
    main()
