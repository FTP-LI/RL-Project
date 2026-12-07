"""Locate the physical gate for each missing forward entrant and match earlier releases."""
import csv
from pathlib import Path
import numpy as np
from review_nominal_skill_composition_handoff import read, replay

ROOT = Path(__file__).resolve().parents[2]
STAGE = "measured-rise-live-planning-route"

def main():
    folder=ROOT/"records/evaluations"/STAGE
    report=ROOT/"records/reports"/STAGE
    receipt=read(report/"interruption.json")
    ledger=read(folder/"collection.json",receipt["collection_sha256"])
    cfg=read(folder/"protocol.json",ledger["protocol_sha256"])
    branch=ledger["branches"]["selected-first"]
    assert branch["controls"]==1125 and cfg["environment"]["seed"]==1257
    chunks=[dict(part,file=f'{role}/{part["file"]}') for role,arm in (("shared",ledger["prefix"]),("selected-first",branch)) for part in arm["chunks"]]
    pre,entered,passed,reason,peak,_=replay(cfg,folder,dict(chunks=chunks))
    admitted=set(branch["command_entry_worlds"])
    group=set(cfg["seven_command"]["groups"]["forward"])
    with np.load(folder/"initial.npz") as z:
        initial=z["qpos"]
    past={}
    for name in ("getup-guidance-full-route","neck-contact-full-route"):
        node=read(ROOT/"project.json")["goal_execution"][name.replace("-","_")]
        ledger_file=ROOT/node["collection"]
        old=ledger_file.parent
        old_ledger=read(ledger_file,node["collection_sha256"])
        old_cfg=read(old/"protocol.json",old_ledger["protocol_sha256"])
        assert group==set(old_cfg["seven_command"]["groups"]["forward"])
        with np.load(old/"initial.npz") as z:
            np.testing.assert_array_equal(z["qpos"],initial)
        for role,arm in old_ledger["branches"].items():
            past[name+"_"+role]=set(arm["command_entry_worlds"])
    rows=[]
    for w in sorted(group-admitted):
        gate="post-roll-standing-entry" if passed[w] else str(reason[w])
        rows.append(dict(world=w,entered_roll=int(entered[w]),first_missed_gate=gate,
            peak_geometric_deg=round(peak[0,w],2) if entered[w] else "",
            peak_supported_deg=round(peak[1,w],2) if entered[w] else "",
            **{key:int(w in accepted) for key,accepted in past.items()}))
    assert len(rows)==9 and sum(r["entered_roll"] for r in rows)==5
    with (report/"forward-missed-worlds.csv").open("w",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    print([(r["world"],r["first_missed_gate"],r["peak_supported_deg"]) for r in rows])
if __name__=="__main__":
    main()
