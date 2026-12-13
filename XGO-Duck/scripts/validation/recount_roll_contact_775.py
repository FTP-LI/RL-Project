"""Recount the four matched roll trials using standard Python and only repository data."""
from pathlib import Path
import csv,json,hashlib,math
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/roll-contact-775"
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    if not __debug__:raise RuntimeError("Run without -O")
    spec=read(ROOT/"configs/experiments/roll_contact_775_candidate.json")
    frozen=read(ROOT/"configs/experiments/roll_contact_775.json")
    groups=read(ROOT/"configs/experiments/walk_speed_route.json")["seven_command"]["groups"]
    assert sorted(w for group in groups.values() for w in group)==list(range(896))
    decision=read(OUT/"decision.json")
    assert decision["restore"]["sha256"]==frozen["snapshots"]["walk_speed_route/selected-first"]
    assert not decision["hardware_io"] and not decision["learning_updates"]
    pop=rows("worlds.csv");summary=rows("summary.csv")
    lookup={(r["arm"],int(r["world"]),int(r["ms"])):float(r["ground"]) for r in rows("loads.csv")}
    times=rows("events.csv")
    arms=spec["comparison"]+spec["arms"]
    assert len(times)==len(arms)*31*3 and len(lookup)==len(arms)*640*3
    for x in times:
        t=(int(x["k"])-600)*20
        n=sum(lookup[x["arm"],int(x["world"]),i]>.01 for i in range(t-19,t+1))
        assert n==int(x["load_ms"])
    ready=[];ok=True
    for arm in arms:
        records=[r for r in pop if r["arm"]==arm]
        assert sorted(int(x["world"]) for x in records)==list(range(896))
        if arm=="candidate-b":
            assert all(r["ready"]==r["landed"]==r["eligible"]=="" for r in records)
            print(arm,"stopped before admission")
            continue
        ids={int(x["world"]) for x in records if int(x["ready"])}
        ready.append(ids)
        stats=next(x for x in summary if x["arm"]==arm)
        assert int(stats["ready"])==len(ids)
        for key,col in (("rolling","roll_entry"),("eligible","eligible"),("landed","landed")):
            assert int(stats[key])==sum(int(x[col]) for x in records)
        for name,worlds in groups.items():
            count=len(ids.intersection(worlds))
            assert count==int(stats[name])
            if arm in spec["arms"]:ok &= count>=122
        if arm in spec["arms"]:ok &= int(stats["landed"])>=812
        missed=[x for x in times if x["arm"]==arm and x["world"]=="775" and 624<=int(x["k"])<=646 and x["ground"]=="0"]
        assert len(missed)==int(stats["miss775"])
        print(arm,"ready",len(ids),"775",775 in ids,"missed",[int(x["k"]) for x in missed])
    a,b,c=ready
    assert len(a^b)==decision["original_switches"] and len(a)+len(b)==decision["original_total"]
    assert len(c-(a|b))==decision["gained_a"] and len((a&b)-c)==decision["lost_a"]
    stop=decision["stop"]
    assert stop["depth_m"]>stop["limit_m"]==.005 and stop["step"]==700 and stop["world"]==196
    assert not decision["passed"] and decision["candidate_total"] is None
    assert sha(OUT/"guard.npz")==decision["files"]["candidate-b"]["guard.npz"]
    for arm in arms:
        grid=[x for x in times if x["arm"]==arm and x["world"]=="775" and 624<=int(x["k"])<=646]
        n=sum(r["ground"]=="0" for r in grid)
        assert n==int(next(x for x in summary if x["arm"]==arm)["miss775"])
        assert all(abs(float(v["angle"])-float(u["angle"])-float(v["weighted"])+float(u["weighted"])-float(v["lost"]))<1e-6 for u,v in zip(grid,grid[1:]))
    trace=rows("motion.csv")
    assert len(trace)==840
    for arm in arms:
        peak=max(float(v["weighted"]) for v in trace if v["arm"]==arm and v["world"]=="775")
        score=next(x for x in summary if x["arm"]==arm)
        assert abs(peak-float(score["peak775"]))<1e-7
    assert len(rows("differences.csv"))==len((a|b|c)-(a&b&c))
    deliveries=rows("delivery.csv");assert len(deliveries)==8
    for v in deliveries:
        assert int(v["n"])==int(summary[0]["rolling"]) and math.isclose(float(v["after775"])-float(v["before775"]),-.002,abs_tol=1e-6)
    metadata=read(OUT/"clip.json")
    assert sha(OUT/"slow-motion.mp4")==metadata["sha256"] and sha(OUT/"poses.npz")==metadata["poses_sha256"]
    print("switches",len(a^b),"guard at",stop["step"],"gate",decision["passed"])
    print("PASS",len(pop),"world records",len(times),"contact rows",metadata["frames"],"frames")
if __name__=="__main__":main()
