"""Locate pre-intervention differences using the common restored frame and time-aligned controls."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
STAGE="getup-standing-early-blend"

def checked(path,digest):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==digest
    return path

def audit(stage):
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(src.read_bytes())
    roles=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())["standing_pair"]["roles"][1:]
    journal=json.loads(checked(src.parent/"standing-transfer.json",meta["standing_transfer_sha256"]).read_bytes())
    first={(e["role"],e["world"]):e["first"] for e in journal}
    worlds=sorted({w for _,w in first})
    fork=meta["late_control"]
    assert fork==365
    snapshots=meta["late_fork"]
    assert all(snapshots[role]==snapshots[roles[0]] for role in roles)
    traces={}
    for role in roles:
        br=meta["branches"][role]
        sub=src.parent/role
        with np.load(checked(sub/"pre-roll-standing.npz",br["standing_sha256"])) as z:
            sent=z["actual_target"][fork-100:450-100,worlds]
        flags=[];angles=[];ticks=[]
        for part in br["chunks"]:
            if part["last"]<=fork or part["first"]>450:continue
            with np.load(checked(sub/part["file"],part["sha256"])) as z:
                use=(z["control"]>fork)&(z["control"]<=450)
                ticks.extend(z["control"][use])
                flags.append(np.concatenate([z["head_contact"][use][:,worlds,None],z["foot_contact"][use][:,worlds]],axis=2))
                angles.append(z["joint_positions"][use][:,worlds])
        np.testing.assert_array_equal(ticks,np.arange(fork+1,451))
        traces[role]=sent,np.concatenate(flags),np.concatenate(angles)
    rows=[]
    cand=roles[-1]
    for role in roles[:-1]:
        for j,w in enumerate(worlds):
            start=first[cand,w]
            def when(mask,base):
                index=np.flatnonzero(mask)
                return int(base+index[0]) if index.size else None
            t0,f0,q0=traces[role]
            t1,f1,q1=traces[cand]
            target_diff=np.max(abs(t1[:,j]-t0[:,j]),axis=1)
            diff=when(target_diff>3e-5,fork)
            contact=when(np.any(f0[:,j]!=f1[:,j],axis=1),fork+1)
            joint=when(np.max(abs(q0[:,j]-q1[:,j]),axis=1)>.01,fork+1)
            rows.append(dict(world=w,reference=role,reference_start=first[role,w],candidate_start=start,
                     advance_ms=(first[role,w]-start)*20,first_target_difference=diff,
                     max_target_difference_at_start_rad=target_diff[start-fork],
                     first_contact_difference=contact,first_joint_difference_over_0p01=joint,
                     contact_difference_before_effect=int(contact is not None and contact<=start)))
    if stage==STAGE:
        with (ROOT/"records/reports"/stage/"timing.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for r in rows:
        if r["world"] in (176,677):print(r)

if __name__=="__main__":audit(STAGE)
