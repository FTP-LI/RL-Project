"""Compare the same left-turn-assigned world across six development rolls."""
import csv
import json

import numpy as np
from compare_online_command_admission import STAGES
from compare_world216_entry import ROOT, verified
from roll_metrics import progress


def main():
    nodes = json.loads((ROOT / "project.json").read_bytes())["goal_execution"]
    out = ROOT / "records/reports/standing-handoff-motion"
    summaries, series, entry_joints = [], [], []
    for stage in STAGES:
        node = nodes[stage]
        path = verified(ROOT / node["collection"], node["collection_sha256"])
        raw = json.loads(path.read_bytes())
        cfg = json.loads(verified(ROOT / node["protocol"], node["protocol_sha256"]).read_bytes())
        assert 244 in cfg["seven_command"]["groups"]["turn-left"]
        for role, branch in raw["branches"].items():
            if "command_entry_worlds" not in branch:
                continue
            keys = ["quaternion", "ground_contact", "original_feet", "head_contact", "roll_phase", "height", "angular_velocity", "qpos", "qvel"]
            chunks = {key: [] for key in keys}
            steps = []
            for part in branch["chunks"]:
                if part["last"] < 600 or part["first"] > 1100:
                    continue
                with np.load(verified(path.parent / role / part["file"],part["sha256"])) as archive:
                    mask = (archive["control"] >= 600) & (archive["control"] <= 1100)
                    steps.extend(archive["control"][mask].tolist())
                    for key in keys:
                        chunks[key].append(archive[key][mask, 244:245])
            np.testing.assert_array_equal(steps, np.arange(600, 1101))
            trace = {key: np.concatenate(parts) for key, parts in chunks.items()}
            geometric, supported, _ = progress(trace)
            geo, support = np.degrees(geometric[:, 0]), np.degrees(supported[:, 0])
            landed = np.flatnonzero(trace["roll_phase"][:, 0] == 2)
            last = int(landed[0]) if landed.size else len(steps)-1
            head = np.flatnonzero(trace["head_contact"][:last+1, 0])
            peak = int(np.argmax(support[:last+1]))
            admitted = 244 in branch["command_entry_worlds"]
            boundary=next(x for x in branch["boundaries"] if x["control"]==600)
            with np.load(verified(path.parent/role/boundary["file"],boundary["sha256"])) as z:
                for joint, address, name in zip(range(14), raw["qpos_joint_addresses"], cfg["walking"]["joint_names"], strict=True):
                    entry_joints.append(dict(stage=stage,role=role,name=name,
                        angle_rad=trace["qpos"][0,0,address],speed_rad_s=trace["qvel"][0,0,address-1],
                        previous_target_rad=z["previous_target"][244,joint],sent_target_rad=z["actual_target"][244,joint]))
            summaries.append(dict(stage=stage, role=role, source_sha256=node["collection_sha256"],
                entry_height_m=trace["height"][0,0],entry_speed_rad_s=np.linalg.norm(trace["angular_velocity"][0,0]),
                admitted=int(admitted), landing_step=steps[last] if landed.size else "",
                first_head_step=steps[head[0]] if head.size else "", peak_support_step=steps[peak],
                peak_supported_deg=support[peak], geometric_at_peak_deg=geo[peak]))
            for i in range(last+1):
                left, right = trace["original_feet"][i,0]
                series.append(dict(stage=stage, role=role, step=steps[i], ms=20*i, admitted=int(admitted),
                    geometric_deg=geo[i], supported_deg=support[i], head=int(trace["head_contact"][i,0]),
                    left=int(left), right=int(right), height_m=trace["height"][i,0]))
    for name, data in (("world-244-rolls", summaries), ("world-244-roll-timeline", series), ("world-244-entry-joints",entry_joints)):
        with (out / (name+".csv")).open("w", newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    for row in summaries:
        print(row["stage"], row["role"], row["admitted"], row["first_head_step"], row["peak_support_step"], round(row["peak_supported_deg"],2), row["landing_step"])


if __name__ == "__main__":
    main()
