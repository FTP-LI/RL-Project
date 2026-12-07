"""Compare the admission bottleneck by assigned command across complete development entries."""
import csv,json
from collections import Counter
import numpy as np
from compare_world216_entry import ROOT,verified

STAGES=("getup_guidance_full_route","neck_contact_full_route","online_route_with_entry_receipts")


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    out=ROOT/"records/reports/online-route-with-entry-receipts";runs={};stats=[]
    for stage in STAGES:
        n=nodes[stage];file=verified(ROOT/n["collection"],n["collection_sha256"])
        raw=json.loads(file.read_bytes());p=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
        reached_by_group=p["seven_command"]["groups"];world_group={w:k for k,ws in reached_by_group.items() for w in ws}
        assert len(world_group)==896 and p["environment"]["seed"]==1257
        for arm,b in raw["branches"].items():
            if "command_entry_worlds" not in b:continue
            admitted=set(b["command_entry_worlds"]);entered=ready=None;landed=set()
            for chunk in b["chunks"]:
                if chunk["last"]<600 or chunk["first"]>1100:continue
                with np.load(verified(file.parent/arm/chunk["file"],chunk["sha256"])) as z:
                    controls=z["control"]
                    if 600 in controls:
                        i=np.flatnonzero(controls==600).item()
                        entered=set(np.flatnonzero((z["mode"][i]==1)&(z["roll_phase"][i]==1)))
                    phase=z["roll_phase"][(controls>=600)&(controls<=1100)]
                    landed.update(np.flatnonzero((phase==2).any(axis=0)))
                    if 1100 in controls:ready=set(np.flatnonzero(z["roll_ready"][np.flatnonzero(controls==1100).item()]))
            assert admitted<=ready<=landed<=entered
            causes={w:("admitted" if w in admitted else "getup" if w not in entered else "roll" if w not in landed else "postroll") for w in world_group}
            runs[(stage,arm)]=causes
            for cmd,ws in reached_by_group.items():
                losses=Counter(causes[w] for w in ws);assert losses["admitted"]==b["command_admission"][cmd]
                stats.append(dict(stage=stage,arm=arm,command=cmd,assigned=len(ws),admitted=losses["admitted"],short_of_122=max(0,122-losses["admitted"]),before_roll=losses["getup"],during_roll=losses["roll"],postroll=losses["postroll"]))
    def save(name,rows):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    save("command-entry-losses.csv",stats)
    repeats=[]
    for w in world_group:
        cc=Counter(run[w] for run in runs.values());lost=len(runs)-cc["admitted"]
        if lost:repeats.append(dict(world=w,command=world_group[w],observed_runs=len(runs),missed=lost,before_roll=cc["getup"],during_roll=cc["roll"],postroll=cc["postroll"]))
    repeats.sort(key=lambda r:(-r["missed"],r["world"]));save("repeated-admission-losses.csv",repeats)
    print("Runs",len(runs),"current",[(r["arm"],r["command"],r["admitted"],r["before_roll"],r["during_roll"]) for r in stats if r["stage"]==STAGES[-1] and r["short_of_122"]], "highest recurrence",repeats[:5])


if __name__=="__main__":main()
