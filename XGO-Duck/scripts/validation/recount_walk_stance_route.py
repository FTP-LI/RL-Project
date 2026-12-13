"""Read back the public route evidence using only the Python standard library."""
from pathlib import Path
from collections import defaultdict
from statistics import fmean
import csv
import hashlib
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[2]
def verify(stage):
    if not __debug__:raise RuntimeError("Please run without -O")
    folder=ROOT/"records/reports"/stage
    independent=stage.endswith("independent")
    def data(name):return json.loads((folder/name).read_bytes())
    def rows(name):
        with (folder/name).open(encoding="utf-8-sig") as stream:return list(csv.DictReader(stream))
    scores=data("analysis.json")
    runs={"independent":scores["result"]} if independent else scores["results"]
    assert not scores["hardware_io"] and not scores["learning_updates"]
    videos=data("video-check.json"); inputs=data("inputs.json")
    commands={(r["role"],r["command"]):r for r in rows("commands.csv")}
    stages={(r["role"],r["command"]):r for r in rows("admission.csv") if r["source"]=="trial"}
    speed=defaultdict(dict)
    if (folder/"worlds.csv").is_file():
        for row in rows("worlds.csv"):
            group=speed[row["role"],row["command"]]
            assert row["world"] not in group
            group[row["world"]]=[float(row[f"s{n:02}"]) for n in range(1,21)]
    verdict=[];gains=[]
    for role,run in runs.items():
        vid=videos[role]
        assert hashlib.sha256((folder/(role+".mp4")).read_bytes()).hexdigest()==vid["sha256"]==run["video"]["sha256"]
        assert vid["seconds"]==run["controls"]*.02 and vid["frames"]==run["video"]["frames"]
        poses=run["getup"]
        ok=all(v["passed"] and v["timely_holds"]>=.95*v["episodes"] for basis in ("actual","requested") for v in poses[basis].values())
        assert all(sum(v["episodes"] for v in poses[b].values())==896 for b in ("actual","requested"))
        finished=run["controls"]==2125
        if finished:
            assert abs(inputs[role]["lateral_amplitude"]-.28)<1e-6
            assert abs(next(i["actual"] for i in inputs[role]["forward"] if i["control"]==1340)-.189)<1e-6
        total=0
        for name,count in (run["command_admission"] or {}).items():
            idx=(role,name);r=commands[idx];a=stages[idx]
            assert int(r["admitted"])==count==int(a["admitted"])
            assert int(a["roll_entry"])+int(a["before_roll"])==128==count+int(a["before_roll"])+int(a["after_roll"])
            if not finished:continue
            sc=run["commands"][name];stats=sc["original_command_score"]
            total+=sc["complete"]
            assert sc["complete"]==int(r["complete"])<=stats["successes"]<=count
            ok &= sc["complete"]>=122 and stats["functional_development_pass"]
            if name not in ("forward","strafe-left","strafe-right"):continue
            assert len(speed[idx])==count
            assert set(speed[idx])=={str(x["world"]) for x in stats["episode_scores"]}
            target=.15 if name=="forward" else .08
            for start,key in ((0,"full_mae"),(5,"steady_mae")):
                v=fmean(abs(x-target) for series in speed[idx].values() for x in series[start:])
                assert math.isclose(v,float(r[key]),abs_tol=1e-8)
                if not independent:gains.append(v<float(r["baseline_"+key]))
            print(role,name,"steady MAE",round(float(r["steady_mae"]),6))
        if finished:assert total==run["complete"]
        ok &= finished and total>=852 and run["roll_complete"]>=812
        assert ok==run["passed_development_gate"]
        verdict.append(ok)
        print(role,"seconds",vid["seconds"],"roll",run["roll_complete"],"complete",total if finished else "not measured","pass",ok)
    if independent:
        assert all(verdict)==scores["passed"]
    else:
        proof=data("qualification.json");pair=data("repeat-decision.json")
        a,b=(pair["comparison"][x] for x in ("original","trial"))
        assert b["roll"]==sum(x["roll_complete"] for x in runs.values())
        assert sum(a["groups"].values())==sum(int(r["baseline_complete"]) for r in commands.values())
        if all(verdict):
            for name in a["groups"]:
                assert b["groups"][name]==sum(x["commands"][name]["complete"] for x in runs.values())
        kept=all(verdict) and b["roll"]>=a["roll"] and all(b["groups"][n]>=v for n,v in a["groups"].items())
        assert all(verdict)==proof["passed_both"] and kept==proof["retained"]
        assert proof["improved"]==(len(gains)==12 and all(gains))
        decision=data("joint-decision.json")
        if stage=="walk-stance-route":
            clip=data("rise-clip.json")
            assert clip["frames"]==len(clip["controls"])==363
            for name,key in [("rise-439.mp4","sha256"),("rise-439.npz","source")]:
                assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==clip[key]
            rise=rows("rise.csv")
            assert len(rise)==len(set((r["source"],r["role"],r["world"]) for r in rise))==3584
            for src,totals in [("online_standing_transfer",a),("walk_stance_route",b)]:
                for basis,groups in totals["poses"].items():
                    for pose,score in groups.items():
                        batch=[r for r in rise if r["source"]==src and r[basis]==pose]
                        assert [sum(int(r["passed"]) for r in batch),len(batch)]==score
            print("PASS 439 slow motion and 3584 individual rise records")
        accepted=True
        for basis in ("requested","actual"):
            for pose,(hits,count) in a["poses"][basis].items():
                good=sum(run["getup"][basis][pose]["timely_holds"] for run in runs.values())
                n=sum(run["getup"][basis][pose]["episodes"] for run in runs.values())
                assert [good,n]==b["poses"][basis][pose]
                ok=n>0 and good*count>=hits*n and good*100>=95*n
                assert ok==decision["posture_retention"][basis][pose]
                accepted &= ok
        assert (accepted and kept)==decision["route_passed"]
        assert (accepted and kept and proof["improved"])==proof["low_friction_pass"]
        print("Low friction",proof["low_friction_pass"])
    print("PASS",len(runs),"recordings",len(commands),"command groups")
if __name__=="__main__":verify(sys.argv[1] if len(sys.argv)>1 else "walk-stance-route")
