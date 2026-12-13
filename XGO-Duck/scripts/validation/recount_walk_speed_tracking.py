"""Reproduce published per-second metrics and pass decisions offline. Standard library only."""
from pathlib import Path
from collections import defaultdict
from statistics import fmean
import csv,json,hashlib,math
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/walk-speed-tracking"
def read(p):return json.loads(p.read_bytes())
def sha(p):
    data=p.read_bytes()
    if p.suffix in (".py",".csv",".md",".json"):data=data.replace(b"\r\n",b"\n")
    return hashlib.sha256(data).hexdigest()
def rows(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def close(a,b,eps=1e-8):
    assert math.isclose(float(a),float(b),abs_tol=eps),(a,b)
def series(row):
    return [float(row[f"s{i:02}"]) for i in range(1,21)]
def main():
    if not __debug__:raise RuntimeError("Do not use -O")
    cfg=ROOT/"configs/experiments/walk_speed_tracking.json"
    original=read(cfg)
    assert sha(OUT/"phases.csv")==original["diagnosis_sha256"]
    initial=defaultdict(list)
    for row in rows("per-world.csv"):initial[row["role"],row["command"]].append(series(row))
    assert len(initial)==6
    for row in rows("phases.csv"):
        v=initial[row["role"],row["command"]]
        assert len(v)==int(row["n"])
        mean=list(map(fmean,zip(*v)))
        target=float(row["target"])
        close(row["first_s"],mean[0]);close(row["s2_4"],fmean(mean[1:4]))
        close(row["s5"],mean[4]);close(row["s6_20"],fmean(mean[5:]))
        close(row["gap_m"],sum(target-s for s in mean))
        print(row["role"],row["command"],"last 15 s / net distance gap",f'{float(row["s6_20_gap_m"])/float(row["gap_m"]):.1%}')
    if not (OUT/"decision.json").exists():
        print("Baseline verified");return
    result=read(OUT/"decision.json");extra=cfg.with_name("walk_speed_lateral.json")
    assert result["protocol_sha256"]==sha(cfg) and result["lateral_extension_sha256"]==sha(extra)
    assert not any(result[k] for k in ("learning_updates","holdout_used","hardware_io"))
    forward=cfg.with_name("walk_speed_forward.json")
    assert result["forward_extension_sha256"]==sha(forward)
    controls=tuple(original["arms"])+tuple(read(extra)["arms"])+tuple(read(forward)["arms"])
    matched={(r["role"],r["arm"],r["command"]):r for r in rows("matched.csv")}
    scores=defaultdict(list);per=defaultdict(dict)
    for row in rows("outcomes.csv"):
        key=(row["role"],row["arm"],row["command"]);scores[key].append(row)
        assert int(row["complete"])==int(row["eligible"])*int(row["success"])
    for row in rows("matched-worlds.csv"):
        key=(row["role"],row["arm"],row["command"])
        assert row["world"] not in per[key]
        per[key][row["world"]]=series(row)
    assert len(per)==2*len(controls)*3 and len(matched)==2*len(controls)*7
    for key,group in scores.items():
        r=matched[key]
        ids={i["world"] for i in group}
        assert len(ids)==len(group)==int(r["entered"])==result["snapshots"][key[0]]["admission"][key[2]]
        assert sum(int(i["complete"]) for i in group)==int(r["complete"])
        assert sum(int(i["success"]) for i in group)==int(r["successes"])
        if key not in per:continue
        assert set(per[key])==ids==set(per[key[0],"original-a",key[2]])
        vals=list(per[key].values())
        target=.15 if key[-1]=="forward" else .08
        close(fmean(fmean(v) for v in vals),r["speed"],1e-5)
        for lo,label in ((0,"full_mae"),(5,"steady_mae")):
            close(fmean(abs(x-target) for v in vals for x in v[lo:]),r[label])
        close(fmean(fmean(v[5:]) for v in vals),r["steady"])
    assert set(scores)==set(matched)
    for role in original["roles"]:
        for basis in ("requested","actual"):
            ls=[p for p in rows("postures.csv") if p["role"]==role and p["basis"]==basis]
            assert len(ls)==4 and sum(int(p["total"]) for p in ls)==896 and all(int(p["timely"])*100>=95*int(p["total"]) and p["passed"]=="True" for p in ls)
        for arm in controls:
            record=result["results"][role][arm]
            groups=[v for (ro,a,n),v in matched.items() if ro==role and a==arm]
            complete=sum(int(v["complete"]) for v in groups)
            assert complete==record["complete"]
            passed=complete>=852 and result["snapshots"][role]["roll_complete"]>=812 and all(int(v["complete"])>=122 and v["functional"]=="True" for v in groups)
            assert passed==record["passed"]
    for arm,decision in result["decision"].items():
        pairs=[p for p in rows("paired.csv") if p["arm"]==arm]
        assert len(pairs)==(4 if arm.startswith("forward-") else 8)
        good=True
        for p in pairs:
            ro,n,ref=p["role"],p["command"],p["reference"]
            a,b=matched[ro,ref,n],matched[ro,arm,n]
            keep=all(int(v["complete"])>=int(matched[ro,ref,j]["complete"]) and v["functional"]=="True" for (s,k,j),v in matched.items() if s==ro and k==arm)
            assert (p["keep_groups"]=="True")==keep
            good &= keep
            for label in ("steady","full"):
                diff=float(a[label+"_mae"])-float(b[label+"_mae"])
                close(diff,p[label+"_improvement"])
                good &= diff>0
        assert good==decision["paired_pass"]
        print(arm,"paired",good,"full gates",decision["both_routes_passed"])
    clip=read(OUT/"clip.json")
    assert clip["sha256"]==sha(OUT/"comparison.mp4") and clip["frames"]==len(clip["steps"])
    assert len(rows("walk-frames.csv"))==6*clip["frames"]
    assert all(int(v["worlds"])==int(v["changed_actors"]) and float(v["max_export_error"])<2e-5 for v in rows("counterfactual.csv"))
    print("PASS",len(matched),"groups",len(per),"speed panels",clip["frames"],"frames")
if __name__=="__main__":main()
