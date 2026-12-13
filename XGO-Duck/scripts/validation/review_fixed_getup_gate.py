"""Recount the standing gate from public CSV files using only the Python standard library."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
FIXED={152,176,223,297,404,428,439,677}


def check(stage):
    directory=ROOT/"records/reports"/stage
    decision=json.loads((directory/"decision.json").read_bytes())
    verdict=json.loads((directory/"target-verdict.json").read_bytes())
    with (directory/"world-results.csv").open(encoding="utf8") as f:
        raw=list(csv.DictReader(f))
    roles=decision["role_order"]
    assert len(roles)==4 and len(raw)==4*896
    groups={role:{int(r["world"]):r for r in raw if r["role"]==role} for role in roles}
    reference,a,b,candidate=roles
    success={}
    summary={}
    for role,rows in groups.items():
        assert set(rows)==set(range(896))
        entry={w for w,r in rows.items() if int(r["roll_entry"])}
        complete={w for w,r in rows.items() if all(int(r[k]) for k in ("timely","terminal","roll_entry"))}
        assert complete=={w for w,r in rows.items() if int(r["complete"])}
        success[role]=complete
        assert len(complete)==decision["roles"][role]["complete"]
        summary[role]=dict(entered=len(entry),complete=len(complete),fixed=sorted(complete&FIXED),
                           entry_without_complete=sorted(entry-complete))
    maintained=coverage=True
    rates={}
    for basis in ("requested","actual"):
        rates[basis]={}
        for pose in ("prone","supine","left-side","right-side"):
            ids={w for w,r in groups[reference].items() if r[basis]==pose}
            assert ids and all(ids=={w for w,r in g.items() if r[basis]==pose} for g in groups.values())
            counts={n:sum(int(g[w]["timely"]) for w in ids) for n,g in groups.items()}
            maintained &= counts[candidate]>=max(counts.values())
            coverage &= 100*counts[candidate]>=95*len(ids)
            rates[basis][pose]=dict(total=len(ids),timely=counts)
    gains=(FIXED&success[candidate])-success[reference]-success[a]-success[b]
    if stage=="getup-standing-early-blend":
        with (directory/"timing.csv").open(encoding="utf8") as f:
            timing=list(csv.DictReader(f))
        with (directory/"first-packet.csv").open(encoding="utf8") as f:
            delivered={int(r["world"]) for r in csv.DictReader(f) if r["role"]==candidate and
                       float(r["tilt_deg"])>15 and abs(float(r["difference_rad"]))>3e-5}
        delivered={w for w in delivered if all(any(int(r["world"])==w and r["reference"]==role and
                   int(r["advance_ms"])>0 for r in timing) for role in [a,b])}
    elif stage=="getup-second-dwell":
        with (directory/"dwell-delivery.csv").open(encoding="utf8") as f:
            delivered={int(r["world"]) for r in csv.DictReader(f) if r["first_changed"] and
                       int(r["step"])<=int(r["first_changed"])<400 and abs(float(r["delta_rad"]))>3e-5}
    else:
        with (directory/"history-delivery.csv").open(encoding="utf8") as f:
            packets=[r for r in csv.DictReader(f) if r["role"]==candidate and int(r["delivered"])]
        assert all(abs(float(r["delta_rad"]))>3e-5 and int(r["control"])<550 for r in packets)
        if stage=="getup-standing-knee-carry":
            assert all(int(r["extension"]) and not int(r["trigger"]) for r in packets)
        delivered={int(r["world"]) for r in packets}
    verified=sorted(gains&delivered)
    eligible=bool(len(verified)>=2 and maintained and coverage)
    assert verified==verdict["verified_common_fixed_gains"] and eligible==verdict["eligible"]
    assert coverage==verdict["coverage"] and maintained==verdict["maintained"]
    return dict(stage=stage,roles=summary,postures=rates,eligible=eligible,coverage=coverage,maintained=maintained,
                changed=sorted(delivered),common_gains=verified)


if __name__=="__main__":
    stages=sys.argv[1:] or ["getup-standing-early-blend","getup-standing-knee-history","getup-standing-knee-carry"]
    for name in stages:
        result=check(name)
        print(name,"common_gains",result["common_gains"],"eligible",result["eligible"])
        for role,stats in result["roles"].items():
            print(role,stats)
