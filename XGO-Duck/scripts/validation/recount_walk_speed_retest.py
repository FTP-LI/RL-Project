"""Recount command success and matched speed error directly from the portable CSVs."""
from recount_roll_boundary_77 import root,rows,read,sha
from statistics import mean
from math import isclose
D=root/"walk-speed-retest"
NAMES=("forward","strafe-left","strafe-right")
GROUPS=("stand","forward","backward","turn-left","turn-right","strafe-left","strafe-right")
def main():
    assert __debug__
    trials=rows(D/"groups.csv")
    worlds=rows(D/"worlds.csv")
    speeds=rows(D/"speeds.csv")
    labels=rows(D/"performance.csv")
    decisions=read(D/"progress.json")
    assert len(trials)==sum(len(k) for k in decisions.values())
    states={};reference={};counts={}
    for row in trials:
        role,arm=row["role"],row["arm"]
        key=(role,arm)
        assert key not in counts
        def match(r):return (r["role"],r["arm"])==key
        batch=list(filter(match,worlds))
        assert len(batch)==896 and {int(i['world']) for i in batch}==set(range(896))
        stable={(v["command"],v["world"],v["ready"],v["eligible"]) for v in batch}
        assert stable==states.setdefault(role,stable)
        for k in ("ready","eligible","complete"):
            assert int(row[k])==sum(int(v[k]) for v in batch)
        assert all(int(i["complete"])<=int(i["eligible"])<=int(i["ready"]) for i in batch)
        counts[key]=[int(row[name]) for name in GROUPS]
        for name in GROUPS:
            section=[i for i in batch if i["command"]==name]
            assert len(section)==128 and sum(int(x["complete"]) for x in section)==int(row[name])
        assert sum(counts[key])==int(row["complete"])==decisions[role][arm]["complete"]
        ok=row["functional"]=="1" and min(counts[key])>=122 and int(row["complete"])>=852
        if not arm.startswith("original"):
            for ref in ("original-a","original-b"):
                ok &= all(x>=y for x,y in zip(counts[key],counts[(role,ref)]))
        for i,name in enumerate(NAMES):
            data=[r for r in speeds if match(r) and r["command"]==name]
            meta,=[r for r in labels if match(r) and r["command"]==name]
            ids={r["world"] for r in batch if r["command"]==name and r["ready"]=="1"}
            assert len(ids)==len(data)==int(meta["n"]) and ids=={r["world"] for r in data}
            target=.08 if i else .15
            for start,metric in [(1,"full_mae"),(6,"steady_mae")]:
                value=mean(abs(float(x[f's{j:02}'])-target) for x in data for j in range(start,21))
                assert isclose(float(meta[metric]),value,abs_tol=1e-10)
                reference[role,arm,name,metric]=value
                if arm=="combined" or arm.startswith("forward" if i==0 else "lateral"):
                    ok &= all(value<reference[role,r,name,metric] for r in ("original-a","original-b"))
        assert ok==bool(int(row["passed"]))==decisions[role][arm]["passed"]
        print(role,arm,row["complete"],"passed",ok)
    if (D/'decision.json').exists():
        decision=read(D/'decision.json')
        assert decisions==decision['results']
        passed=all(set(decisions[r])=={"original-a","original-b","forward-0135","lateral-028","combined"} and all(x["passed"] for x in decisions[r].values()) for r in ("selected-first","selected-repeat"))
        assert passed==decision["passed"]
        print("Combined admission",passed)
    clip=read(D/"clip.json")
    assert sha(D/"comparison.mp4")==clip["sha256"] and sha(D/"walk-poses.npz")==clip["pose_sha256"]
    frames=rows(D/"walk-frames.csv")
    assert len(frames)==clip["frames"]*6
    for f in frames:
        k=int(f['step'])
        if k>0 and k%50==0:
            x,=[z for z in speeds if z['role']==clip['role'] and z['arm']==f['arm'] and z['world']==f['world']]
            assert abs(float(x[f"s{k//50:02}"])-float(f["mean_speed"]))<1e-6
    print("PASS: audited",len(trials),"branches using grouped completion and per-world second averages")
if __name__=="__main__":main()
