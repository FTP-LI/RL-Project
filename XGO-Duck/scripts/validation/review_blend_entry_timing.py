"""Measure what a delayed standing handoff changed on the development release."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np


def read_json(path,expected=None):
    data=path.read_bytes()
    if expected:
        assert hashlib.sha256(data).hexdigest()==expected
    return json.loads(data)


def main():
    name="getup-blend-end-tilt"
    src=Path("records/evaluations")/name
    out=Path("records/reports")/name
    gate=read_json(out/"target-verdict.json")
    col=read_json(src/"collection.json",gate["collection_sha256"])
    events=read_json(src/"entry-forecast.json",col["entry_forecast_sha256"])
    transfers=read_json(src/"standing-transfer.json",col["standing_transfer_sha256"])
    score=read_json(out/"decision.json")
    roles=score["role_order"][1:]
    with (out/"world-results.csv").open() as f:
        scores={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    worlds=sorted({e["world"] for e in events})
    rows=[]
    for role in roles:
        for w in worlds:
            es=[e for e in events if e["role"]==role and e["world"]==w]
            ts=[e for e in transfers if e["role"]==role and e["world"]==w]
            first=min((e["control"] for e in es),default=None)
            start=min((e["first"] for e in ts),default=None)
            delays=[e for e in es if e["withheld"]]
            if first is None and start is not None:
                assert start<=col["late_control"]
                first=start
            r=scores[role,w]
            rows.append(dict(role=role,world=w,first_eligible=first,first_handoff=start,
                             delay_ms=(start-first)*20 if first is not None and start is not None else "",
                             withheld=len(delays),max_change_rad=max((np.max(np.abs(np.subtract(e["no_handoff_target"],e["usual_target"]))) for e in delays),default=0),
                             first_predicted_tilt_deg=es[0]["predicted_tilt_deg"] if es else "",
                             timely=r["timely"],terminal=r["terminal"],roll_entry=r["roll_entry"],complete=r["complete"]))
    with (out/"entry-timing.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print([r for r in rows if r["withheld"]])


if __name__=="__main__":
    main()
