"""Quantify repeat disagreement with identical first targets and restored physical state."""
import csv,itertools
import numpy as np
from test_roll_entry_gravity import KEY,REPORT,ROLES,dev
from review_roll_landing_net_progress import read_window

def save(name,rows):
    with (REPORT/name).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    node=dev.read(dev.PROJECT)["goal_execution"][KEY];file=dev.ROOT/node["collection"]
    ledger=dev.read(file,node["collection_sha256"]);cfg=dev.read(file.parent/"protocol.json",ledger["protocol_sha256"])
    with (REPORT/"world-results.csv").open() as s:rows=list(csv.DictReader(s))
    all_ids=sorted(int(r["world"]) for r in rows if r["role"]==ROLES[0] and int(r["roll_entered"]))
    sets=[{int(r["world"]) for r in rows if r["role"]==role and int(r["landed"])} for role in ROLES]
    assert set(all_ids)==sets[0]|sets[1]
    pairs=[]
    for (a,b) in itertools.combinations(range(len(sets)),2):
        pairs.append(dict(first=ROLES[a],second=ROLES[b],both_landed=len(sets[a]&sets[b]),
            first_only=len(sets[a]-sets[b]),second_only=len(sets[b]-sets[a]),
            neither_among_entrants=len(set(all_ids)-(sets[a]|sets[b]))))
    save("paired-landings.csv",pairs)
    ceilings=[]
    for role in ROLES:
        for command,ids in cfg["seven_command"]["groups"].items():
            group=[r for r in rows if r["role"]==role and int(r["world"]) in ids]
            entered=sum(int(r["roll_entered"]) for r in group);ad=sum(int(r["admitted"]) for r in group)
            assert ad==ledger["branches"][role]["command_admission"][command] and len(group)==128
            ceilings.append(dict(role=role,command=command,entered_roll=entered,admitted=ad,needed_at_entry=max(0,122-ad),
                missed_before_roll=128-entered,rolled_without_admission=entered-ad))
    save("command-ceilings.csv",ceilings)
    ref=[]
    for role in ROLES[:2]:
        b=ledger["branches"][role]
        ref.append(read_window(file.parent,dict(prefix=ledger["prefix"],role=role,branch=b),all_ids,601,610,
            ("qpos","qvel","original_feet","ground_contact")))
    deltas=[];a,b=ref;disagree=np.isin(all_ids,list(sets[0]^sets[1]))
    for i in range(10):
        j=abs(a["qpos"][i,:,7:]-b["qpos"][i,:,7:]).max(1)
        v=abs(a["qvel"][i]-b["qvel"][i]).max(1)
        f=(a["original_feet"][i]!=b["original_feet"][i]).any(1)
        for name,mask in (("all_entrants",np.ones(len(all_ids),bool)),("landed_in_one_original",disagree)):
            deltas.append(dict(group=name,ms=(i+1)*20,total=int(mask.sum()),joint_difference_gt_1e_minus5=int(((j>1e-5)&mask).sum()),
                max_velocity_difference_gt_1e_minus3=int(((v>1e-3)&mask).sum()),different_foot_contact=int((f&mask).sum()),
                different_ground_contact=int(((a["ground_contact"][i]!=b["ground_contact"][i])&mask).sum())))
    save("original-repeat-onset.csv",deltas)
    print(pairs);print(deltas[:4])
if __name__=="__main__":main()
