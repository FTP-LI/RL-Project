"""Map repeatable command admission losses to the fixed get-up cases using the archived assignments."""
import csv
import json
from pathlib import Path
from check_getup_rebound import FIXED

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/roll-entry-gravity-comparison"


def main():
    cfg=json.loads((ROOT/"configs/experiments/roll_entry_gravity_comparison.json").read_bytes())
    with (OUT/"world-results.csv").open() as f: rows=list(csv.DictReader(f))
    roles=("selected-first","selected-repeat","three-sample-gravity")
    data={(r["role"],int(r["world"])):r for r in rows}
    assert len(rows)==len(data)==896*3
    result=[]
    for name,group in cfg["seven_command"]["groups"].items():
        assert len(set(group))==128
        pre=[];post=[];fixed=[]
        for w in group:
            triplet=[data[r,w] for r in roles]
            entered={r["roll_entered"] for r in triplet}
            assert len(entered)==1
            if any(int(r["admitted"]) for r in triplet):continue
            (pre if entered=={"0"} else post).append(w)
            if w in FIXED:fixed.append(w)
        result.append(dict(command=name,common_pre_roll_ids=" ".join(map(str,pre)),common_post_roll_ids=" ".join(map(str,post)),
            overlap_fixed_getup_ids=" ".join(map(str,fixed)),common_pre_roll=len(pre),common_post_roll=len(post),
            **{role:sum(int(data[role,w]["admitted"]) for w in group) for role in roles}))
    assert sum(r["common_pre_roll"] for r in result)==8
    with (OUT/"repeatable-command-losses.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=result[0]);wr.writeheader();wr.writerows(result)
    for row in result:print(row)


if __name__=="__main__":
    main()
