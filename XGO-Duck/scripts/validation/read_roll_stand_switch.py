"""Read only locally generated, verified roll snapshots. No hardware and no simulator launch."""
from pathlib import Path
import csv,hashlib,json
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/offline-slot-rehearsal'
STAGE='roll-stance-amplitude'
def read(p):return json.loads(p.read_bytes())
def main():
    plan=read(ROOT/'configs/experiments/walk_speed_route.json')['roll_route']
    criteria=plan['roll']['criteria']
    assert criteria["step_dt"]==.02 and criteria["hold_seconds"]==2
    rows=[]
    for role in ('selected-first','selected-repeat'):
        path=OUT.parent/STAGE
        if role=='selected-repeat':path/=role
        result=read(path/'decision.json')
        assert result["passed"]
        for arm in ('candidate-a','candidate-b'):
            snapshot=ROOT/"records/evaluations"/STAGE/arm/role/"entry/command-entry.pt"
            with snapshot.open('rb') as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==result["proof"][arm][snapshot.name]
                f.seek(0)
                controller=torch.load(f,weights_only=False,map_location="cpu")["controller"]
            v=controller["roll_latch"]
            entered=controller["eligibility"]["roll_entry"]
            ready=controller["eligibility"]["roll_ready"]
            start=v["roll.first_ready"];end=v["phase.forward_at"];stand=v["phase.stand_at"]
            assert np.array_equal(start>=0,stand>=0)
            np.testing.assert_array_equal(stand[ready]-start[ready],np.full(ready.sum(),plan["initial_stand_controls"]))
            np.testing.assert_array_equal(end[ready]-stand[ready],np.full(ready.sum(),plan['landing_stand_controls']))
            for w in np.flatnonzero(entered):
                rows.append(dict(role=role,arm=arm,world=w,first_ready=int(start[w]),stable_start=int(start[w]-99) if start[w]>=0 else "",stand_at=int(stand[w]),forward_at=int(end[w]),ready=int(ready[w])))
            print(role,arm,entered.sum(),ready.sum(),np.percentile(start[ready],(0,50,95,100)),(start[ready]-99>85).sum())
    with (OUT/"stand-switch.csv").open('w',encoding='utf8',newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");out.writeheader();out.writerows(rows)
if __name__=='__main__':
    assert __debug__
    main()
