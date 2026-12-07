"""Locate support loss within the 25-packet transfer to the standing policy."""
import csv
import json
from collections import defaultdict
from compare_world216_entry import ROOT, verified


def main():
    out=ROOT/"records/reports/getup-outward-rate"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_outward_rate"]
    path=verified(ROOT/node["collection"],node["collection_sha256"])
    col=json.loads(path.read_bytes())
    src=verified(path.parent/"standing-transfer.json",col["standing_transfer_sha256"])
    events=defaultdict(list)
    for e in json.loads(src.read_bytes()):
        events[e["role"],e["world"]].append(e)
    with (out/"world-results.csv").open() as stream:
        results={(r["role"],int(r["world"])):int(r["complete"]) for r in csv.DictReader(stream)}
    records=[]
    for (role,w),points in events.items():
        start=points[0]["first"]
        if points[0]["control"]!=start:
            continue
        def find(pred):
            return next((20*(e["control"]-start) for e in points if pred(e)),None)
        records.append(dict(role=role,world=w,complete=results[role,w],start=start,
            initial_left_bw=points[0]["feet_bw"][0],initial_right_bw=points[0]["feet_bw"][1],
            first_left_under_0_1_bw_ms=find(lambda e:e["feet_bw"][0]<.1),
            first_right_under_0_1_bw_ms=find(lambda e:e["feet_bw"][1]<.1),
            first_head_contact_ms=find(lambda e:e["head"]),
            first_observed_tilt_above_15_ms=find(lambda e:e["observed_tilt_deg"]>15),
            first_gyro_norm_above_1_ms=find(lambda e:e["observed_speed"]>1)))
    with (out/"support-after-entry.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    for r in records:
        if r["role"]=="outward-rate":
            print(r["world"],r["complete"],*[r[k] for k in list(r)[6:]])


if __name__=="__main__":
    main()
