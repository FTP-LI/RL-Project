"""Offline, stdlib only. Check raw table alignment, group counts and the protected stop."""
from pathlib import Path
import csv,json,hashlib,math
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/"records/reports/roll-solver-77"
def read(n):return json.loads((out/n).read_bytes())
def rows(n):
    with (out/(n+".csv")).open(encoding="utf8") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert __debug__
    cfg=ROOT/"configs/experiments/roll_solver_77.json"
    rule=json.loads(cfg.with_name("roll_solver_77_candidate.json").read_bytes())
    spec=json.loads(cfg.read_bytes())
    assert rule["source"]==sha(cfg) and rule["code"]==sha(Path(__file__).with_name("candidate_roll_solver_77.py"))
    assert rule["evidence"]==sha(out/"original.json")
    verdict=read("decision.json")
    assert verdict["source"]==spec["snapshots"]["walk_speed_route/selected-first"]
    for n,h in read("checksums.json").items():assert sha(out/n)==h,n
    first=read("contacts.json")
    def canonical(arm):
        v=first[arm]
        return sorted((a,b,c,d,e[0]) for a,b,c,d,e in zip(v["geom"],v["pos"],v["dist"],v["frame"],v["efc_address"]))
    base=canonical("original-a")
    assert len(base)==8
    for arm in first:
        seq=canonical(arm)
        assert [p[:4] for p in seq]==[p[:4] for p in base]
        if arm.startswith("candidate"):assert [p[-1] for p in seq]==list(range(14,46,4))
    assert sum(x[-1]!=y[-1] for x,y in zip(base,canonical("original-b")))==4
    frames={(v["arm"],int(v["k"])):v for v in rows("controls")}
    solves={(v["arm"],int(v["ms"])):v for v in rows("solver")}
    assert len(solves)==3680 and len(frames)==236
    diff=rows("differences")
    summary={r["arm"]:r for r in rows("summary")}
    worlds=rows("worlds")
    ready={}
    for name in first:
        for k in range(601,646):
            v=frames[name,k];s=solves[name,20*(k-600)+1]
            assert int(v["ground"])==(int(s["points"])>0) and int(v["head"])==(int(s["head_points"])>0)
        for k in range(624,647):
            prev,cur=frames[name,k-1],frames[name,k]
            delta=lambda field:float(cur[field])-float(prev[field])
            assert abs(delta("weighted")-int(cur["ground"])*delta("angle"))<1e-5
        ids=[r for r in worlds if r["arm"]==name]
        if name=="candidate-b":
            assert not ids and summary[name]["ready"]==""
            continue
        assert sorted(int(r["world"]) for r in ids)==list(range(896))
        ready[name]={int(v["world"]) for v in ids if v["ready"]=="1"}
        assert len(ready[name])==int(summary[name]["ready"])
        for group in {v["group"] for v in ids}:
            sub=[v for v in ids if v["group"]==group]
            assert len(sub)==128 and sum(int(v["ready"]) for v in sub)==int(summary[name][group])
    for key,when in (("right_points",126),("head_points",389)):
        assert next(i for i in range(1,921) if solves["original-a",i][key]!=solves["original-b",i][key])==when
    for group in ("original","candidate"):
        v=[x for x in diff if x["group"]==group]
        assert [int(x["ms"]) for x in v]==list(range(1,921))
        for i,z in enumerate(v,1):
            a,b=(solves[group+"-"+t,i] for t in "ab")
            gap=max(abs(float(a[w])-float(b[w])) for w in ("wx","wy","wz"))
            assert math.isclose(gap,float(z["max_omega"]),abs_tol=5e-6,rel_tol=2e-5)
        onset=lambda key:next(int(x["ms"]) for x in v if float(x[key])>0)
        times=[onset(s) for s in ("qfrc_constraint","max_omega","ctrl","target")]
        assert times==([1,1,9,21] if group=="original" else [21,21,29,41])
        print(group,"constraint, omega, motor, target (ms)",times)
    assert len(ready["original-a"]^ready["original-b"])==verdict["summary"]["original"]["switches"]==32
    assert int(summary["candidate-a"]["forward"])==120<rule["minimum_group"]==122
    guard=verdict["guards"]["candidate-b"]
    fall={int(v["k"]):v for v in rows("guard-196") if v["arm"]=="candidate-b"}
    assert guard["world"]==196 and guard["step"]==max(fall)==697
    assert float(fall[697]["depth_mm"])==guard["depth_mm"]>1000*spec["max_penetration"]==5
    assert next(k for k in range(663,698) if fall[k]["left"]=="0")==674
    assert sha(out/"guard.npz")==verdict["files"]["candidate-b"]["guard.npz"]
    assert verdict["passed"] is False and verdict["summary"]["candidate"]["total"] is None
    clip=read("clip.json")
    assert sha(out/"solver.mp4")==clip["sha256"] and clip["poses"]==sha(out/"poses.npz")
    assert len(clip["steps"])==clip["frames"]==215
    print("PASS 3680 solves, 236 controls, 215 frames | gate False | stop 196 @ 697")
if __name__=="__main__":main()
