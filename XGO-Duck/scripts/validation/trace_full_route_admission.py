"""Find the first unreached route milestone for each assigned command, using saved state and actual admission."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def checked(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,path


def table(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def main(stage):
    root=Path.cwd()
    node=json.loads((root/"project.json").read_bytes())["goal_execution"][stage]
    src=root/node["collection"]
    checked(src,node["collection_sha256"])
    run=json.loads(src.read_bytes())
    protocol=root/node["protocol"];checked(protocol,node["protocol_sha256"])
    cfg=json.loads(protocol.read_bytes())
    start=cfg["composition"]["roll_start_control"]
    finish=cfg["composition"]["roll_to_base_stand_control"]
    admission=cfg["composition"]["command_entry_control"]
    by_world={w:name for name,ws in cfg["seven_command"]["groups"].items() for w in ws}
    assert set(by_world)==set(range(896))
    rows=[];groups=[]
    for role,branch in run["branches"].items():
        reached=set(branch["command_entry_worlds"])
        landed=np.full(896,-1);ready_at=landed.copy();entered=end_ready=reads=None
        for part in branch["chunks"]:
            if part["last"]<start or part["first"]>admission:continue
            path=src.parent/role/part["file"];checked(path,part["sha256"])
            with np.load(path) as z:
                ticks=z["control"]
                np.testing.assert_array_equal(ticks,np.arange(part["first"],part["last"]+1))
                phases=z["roll_phase"]
                if start in ticks:
                    j=start-part["first"]
                    entered=(z["mode"][j]==1)&(phases[j]==1)
                for j,k in enumerate(ticks):
                    if start<=k<=finish:
                        landed[(landed<0)&(phases[j]==2)]=k
                        ready_at[(ready_at<0)&(phases[j]==3)]=k
                if finish in ticks:end_ready=z["roll_ready"][finish-part["first"]].copy()
                if admission in ticks:reads=z["base_stand_reads"][admission-part["first"]].copy()
        assert entered is not None and reads is not None and end_ready is not None
        assert set(reached)<=set(np.flatnonzero(end_ready))<=set(np.flatnonzero(landed>=0))<=set(np.flatnonzero(entered))
        for w in range(896):
            if not entered[w]:loss="before_roll"
            elif landed[w]<0:loss="before_landing_latch"
            elif not end_ready[w]:loss="before_postroll_ready"
            elif w not in reached:loss="before_command_handoff"
            else:loss="admitted"
            rows.append(dict(role=role,world=w,command=by_world[w],milestone=loss,landing_latch=int(landed[w]),
                             first_postroll_ready=int(ready_at[w]),base_stand_reads=int(reads[w])))
        for cmd,ws in cfg["seven_command"]["groups"].items():
            selected=[r for r in rows if r["role"]==role and r["command"]==cmd]
            counts={name:sum(r["milestone"]==name for r in selected) for name in
                ("before_roll","before_landing_latch","before_postroll_ready","before_command_handoff","admitted")}
            assert sum(counts.values())==len(ws)==128 and counts["admitted"]==branch["command_admission"][cmd]
            groups.append(dict(role=role,command=cmd,**counts))
    out=root/"records/reports/live-first-support-full-route"
    out.mkdir(parents=True,exist_ok=True)
    table(out/(stage+"-worlds.csv"),rows);table(out/(stage+"-groups.csv"),groups)
    print(stage,[r for r in groups if r["admitted"]<122])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["getup_guidance_full_route","neck_contact_full_route","live_first_support_full_route"])
    main(p.parse_args().stage)
