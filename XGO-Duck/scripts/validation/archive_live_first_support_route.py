"""Audit first qualified handoffs and keep the measured full-route scores and clips together."""
from unittest.mock import patch
import csv
import numpy as np
import archive_measured_rise_route as archive
import run_live_first_support_route as stage


def main():
    with patch.object(archive,"stage",stage):
        archive.main()
    dev=stage.dev
    node=dev.read(dev.PROJECT)["goal_execution"][stage.KEY]
    src=dev.ROOT/node["collection"]
    result=dev.read(src,node["collection_sha256"])
    rows=[]
    for role,branch in result["branches"].items():
        folder=src.parent/role/"pivot-journal"
        handoffs=dev.read(folder/"live-standing-handoffs.json",branch["handoff_sha256"])
        selected=dev.read(folder/"measured-selection.json",branch["measured-selection.json"])
        by={r["world"]:r for r in handoffs}
        assert len(by)==len(handoffs)
        for case in sorted(selected,key=lambda r:r["world"]):
            w=case["world"];r=by.get(w)
            if r:
                assert case["status"]=="planned" and r["control"]==r["path_entry"] and r["consecutive"]==1
                assert np.isfinite(r["observed_speed"]) and r["observed_speed"]<=1
            rows.append(dict(role=role,world=w,planned=int(case["status"]=="planned"),
                             standing_entry=r["control"] if r else "",speed_rad_s=r["observed_speed"] if r else ""))
    with (stage.REPORT/"online-handoffs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("Audited",sum(r["standing_entry"]!="" for r in rows),"live standing handoffs")


if __name__=="__main__":
    main()
