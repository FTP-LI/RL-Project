"""Recompute solver-time averages, selected scene timing and gates from the lightweight public files."""
import csv,json,math,hashlib
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/roll-landing-196"
def rows(n):
    with (OUT/n).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-5),(a,b)
def main():
    if not __debug__:raise RuntimeError("Do not use -O")
    spec=read(ROOT/"configs/experiments/roll_landing_196_candidate.json")
    verdict=read(OUT/"decision.json")
    assert not verdict["hardware_io"] and not verdict["learning_updates"]
    source=read(ROOT/"configs/experiments/roll_landing_196.json")
    assert verdict["source"]==source["snapshots"]["walk_speed_route/selected-first"]
    archived={int(row["k"]):row for row in rows("archived.csv") if row["arm"]=="candidate-b"}
    assert set(archived)==set(range(640,671))|{700}
    first=next(k for k in range(660,671) if float(archived[k]["pitch_rate"])<0)
    sustained=next(k for k in range(first,668) if all(float(archived[j]["omega"])>1 for j in range(k,k+4)))
    print("archived reversal",first,"four fast samples",sustained)
    assert first==663 and sustained==667 and all(archived[j]["left"]==archived[j]["right"]=="1" for j in range(first,671))
    samples=defaultdict(list)
    for row in rows("solver.csv"):
        t=int(row["end_ms"])
        samples[row["arm"],row["world"],600+(t+19)//20].append(row)
    assert len(samples)==51*2*len(verdict["arms"])
    index={(r["arm"],r["world"],int(r["k"])):r for r in rows("series.csv")}
    for (a,w,k),block in samples.items():
        row=index[a,w,k];ms=20*(k-600)
        dt=1 if k<=660 else 2
        assert [int(v["end_ms"]) for v in block]==list(range(ms-20+dt,ms+1,dt))
        assert all(int(v["dt_ms"])==dt for v in block)
        for name in ("left","right"):
            close(row[name+"_bw"],sum(float(x[name])*dt for x in block)/20)
        close(row["omega"],math.sqrt(sum(float(row[x])**2 for x in ["wx","pitch_rate","wz"])))
    pop=rows("worlds.csv");sets={}
    groups=read(ROOT/"configs/experiments/walk_speed_route.json")["seven_command"]["groups"]
    ok=not verdict["guards"]
    for row in rows("summary.csv"):
        arm=row["arm"];data=[x for x in pop if x["arm"]==arm]
        assert sorted(int(x["world"]) for x in data)==list(range(896))
        if not row["ready"]:
            assert any(x["arm"]==arm for x in verdict["guards"]);continue
        ids={int(x["world"]) for x in data if x["ready"]=="1"}
        assert len(ids)==int(row["ready"])
        sets[arm]=ids
        for name,worlds in groups.items():
            assert len(ids.intersection(worlds))==int(row[name])
        if arm in spec["arms"]:ok &= min(int(row[name]) for name in groups)>=122 and int(row["landed"])>=812
        peak=max(0,max(-float(index[arm,"196",k]["pitch_rate"]) for k in range(667,671)))
        close(row["reverse196"],peak)
        print(arm,len(ids),"196 admitted",196 in ids,"reverse",round(peak,4))
    for r in rows("delivery.csv"):
        close(min(float(r["prior196"]),spec["cap_rad"]),r["actual196"])
        close(index[r["arm"],"196",int(r["readback"])]["ankle_target"],r["actual196"])
    a,b=[sets[k] for k in spec["reference"]]
    assert len(a)+len(b)==spec["required_total"]==verdict["original_total"]
    assert len(a^b)==spec["max_switches"]==verdict["original_flips"]
    if not verdict["guards"]:
        c,d=[sets[k] for k in spec["arms"]]
        assert len(c)+len(d)==verdict["candidate_total"] and len(c^d)==verdict["candidate_flips"]
        ok &= len(c)+len(d)>=len(a)+len(b) and len(c^d)<=len(a^b)
        print("admissions",len(a)+len(b),len(c)+len(d),"different IDs",len(a^b),len(c^d))
    assert ok==verdict["passed"]
    touched={int(v["world"]) for v in pop if v["arm"] in spec["arms"] and int(v["changed"])}
    evidence=rows("before.csv")
    for tag,x,y in (("original",a,b),("candidate",c,d)):
        subset=[v for v in evidence if v["group"]==tag]
        assert {int(v["world"]) for v in subset}==x^y
        for v in subset:
            w=int(v["world"])
            assert (float(v["peak_a"])>=330)==(w in x)
            assert (float(v["peak_b"])>=330)==(w in y)
            assert v["missing_a"]!=v["missing_b"]
            assert int(v["changed"])==int(w in touched)
        print(tag,"different before cap",len(subset),"never capped",len((x^y)-touched))
    early=rows("early-77.csv")
    assert [int(v["k"]) for v in early]==list(range(601,660))
    assert float(early[0]["max_target_delta_rad"])==0 and float(early[0]["max_omega_delta_rad_s"])>0
    for key,first in (("ground_contact",624),("head_contact",624)):
        assert next(int(v["k"]) for v in early if v[key+"_a"]!=v[key+"_b"])==first
    focus=next(x for x in evidence if x["group"]=="candidate" and x["world"]=="77")
    for arm in ("a","b"):
        close(max(float(v["weighted_"+arm]) for v in early),focus["peak_"+arm])
        assert " ".join(v["k"] for v in early[23:46] if not int(v["ground_contact_"+arm]))==focus["missing_"+arm]
    clip=read(OUT/"clip.json")
    assert sha(OUT/"landing.mp4")==clip["sha256"] and len(clip["steps"])==clip["frames"]
    for n,h in clip["pose_hashes"].items():assert sha(OUT/n)==h
    print("gate",ok,"PASS",len(samples),"force windows",clip["frames"],"frames")
if __name__=="__main__":main()
