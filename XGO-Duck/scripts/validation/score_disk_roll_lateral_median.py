"""Verify first-packet input isolation and summarize both roll-entry snapshots."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
STAGE="roll-entry-lateral-median"


def read(path):
    return json.loads(path.read_bytes())


def main():
    spec=read(ROOT/"configs/experiments/roll_entry_lateral_median.json")
    script=Path(__file__).with_name("replay_disk_roll_lateral_median.py")
    assert hashlib.sha256(script.read_bytes()).hexdigest()==spec["source_sha256"]
    out=ROOT/"records/reports"/STAGE
    out.mkdir(exist_ok=True)
    outcomes=[]
    paired=[]
    manifest=[]
    for role in spec["role_order"]:
        sets=[]
        for arm in spec["arms"]:
            folder=ROOT/"records/evaluations"/STAGE/role/arm
            result=read(folder/"result.json")
            for name in ("result.json","world-244-poses.npz","disk-continuation.csv","entry.npz","disk-state-readback.json"):
                path=folder/name
                manifest.append(dict(snapshot=role,arm=arm,file=path.relative_to(ROOT).as_posix(),
                                     size_bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            assert result["role"]==role and result["arm"]==arm and result["snapshot_sha256"]==spec["snapshots"][role]["file_sha256"]
            assert result["restored"]=={k:spec["snapshots"][role][k] for k in ("physical","controller_sha256")}
            assert result["guard"] is None and result["steps"]==525
            with np.load(folder/"entry.npz") as z:
                ids=z["worlds"];target=z["target"];original=z["original"]
            if arm=="original-a":
                reference=original.copy();initial=ids.copy()
            np.testing.assert_array_equal(reference,original)
            np.testing.assert_array_equal(ids,initial)
            dose=abs(target-original).max(axis=1)
            if arm!="lateral-median":
                assert dose.max()<3e-5
            else:
                assert dose.max()>3e-5
            entered,landed,admitted=(set(result[k]) for k in ("entered","landed","admitted"))
            assert admitted<=landed<=entered==set(ids.tolist())
            counts=result["command_admission"];assert sum(counts.values())==len(admitted)
            gate=spec["scores"]
            outcomes.append(dict(snapshot=role,arm=arm,entered=len(entered),landed=len(landed),admitted=len(admitted),
                                 world244_landed=int(244 in landed),world244_admitted=int(244 in admitted),
                                 changed_targets=int((dose>3e-5).sum()),minimum_group=min(counts.values()),
                                 entry_gate=bool(len(landed)>=gate["roll_landed_minimum"] and len(admitted)>=gate["total_admitted_minimum"] and min(counts.values())>=gate["each_command_admitted_minimum"]),**counts))
            sets.append(admitted)
        a,b,c=sets
        for w in range(896):
            paired.append(dict(snapshot=role,world=w,original_a=int(w in a),original_b=int(w in b),candidate=int(w in c)))
    for file,rows in (("route-entry-results.csv",outcomes),("paired-admission.csv",paired),("local-evidence-index.csv",manifest)):
        with (out/file).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print(outcomes)


if __name__=="__main__":
    main()
