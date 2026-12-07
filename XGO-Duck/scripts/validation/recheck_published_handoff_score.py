"""Recompute the public handoff score using Python's standard library and the published CSVs."""
import csv
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[2]
    folder=root/"records/reports/getup-blend-end-tilt"
    with (folder/"world-results.csv").open(encoding="utf-8",newline="") as f:
        records=list(csv.DictReader(f))
    with (folder/"withheld-targets.csv").open(encoding="utf-8",newline="") as f:
        withheld=list(csv.DictReader(f))
    roles=["selected-first","first-support-a","first-support-b","blend-end-tilt"]
    fixed={152,176,223,297,404,428,439,677}
    passing={}
    counts={}
    coverage=True
    for role in roles:
        subset=[r for r in records if r["role"]==role]
        assert len(subset)==896 and {int(r["world"]) for r in subset}==set(range(896))
        passing[role]=set()
        for r in subset:
            complete=all(r[k]=="1" for k in ("timely","terminal","roll_entry"))
            assert complete==(r["complete"]=="1")
            if complete:passing[role].add(int(r["world"]))
        counts[role]={}
        for basis in ("requested","actual"):
            poses=sorted({r[basis] for r in subset})
            assert len(poses)==4
            for pose in poses:
                group=[r for r in subset if r[basis]==pose]
                timely=sum(int(r["timely"]) for r in group)
                counts[role][basis,pose]=(timely,len(group))
                if role==roles[-1]:
                    coverage &= 100*timely>=95*len(group)
        print(role,len(passing[role]),"/ 896; fixed:",sorted(fixed&passing[role]))
    candidate=roles[-1]
    changed={int(r["world"]) for r in withheld if float(r["target_change_rad"])>3e-5}
    gained=sorted(fixed&changed&passing[candidate]-passing[roles[0]]-passing[roles[1]]-passing[roles[2]])
    maintained=all(counts[candidate][key][1]==counts[role][key][1] and
                   counts[candidate][key][0]>=counts[role][key][0] for key in counts[candidate] for role in roles[:-1])
    eligible=len(gained)>=2 and maintained and coverage
    expected=json.loads((folder/"target-verdict.json").read_bytes())
    assert [len(withheld),sorted(changed),gained,coverage,maintained,eligible]==[
        expected[k] for k in ("delayed_packets","changed_worlds","verified_common_fixed_gains","coverage","maintained","eligible")]
    print("Verified common gains:",gained,"; eligible for training:",eligible)


if __name__=="__main__":
    main()
