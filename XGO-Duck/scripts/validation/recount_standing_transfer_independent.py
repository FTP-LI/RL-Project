"""Verify the published independent summaries using Python's standard library."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/standing-transfer-independent"
def read(p):return json.loads(p.read_bytes())
def rows(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    result=read(OUT/"analysis.json")
    record=read(OUT/"check.json")
    plan=read(ROOT/"configs/experiments/standing_transfer_independent.json")
    decision=OUT.parent/"online-standing-transfer/repeat-decision.json"
    assert read(decision)["both_passed"] and result["source_decision"]==hashlib.sha256(decision.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert result["seed"]==plan["environment"]["seed"]==2247 and result["independent"]
    assert not result["hardware_io"] and result["learning_updates"]==0
    assert record["sha256"]==hashlib.sha256((OUT/"route.mp4").read_bytes()).hexdigest()
    z=result["result"]
    assert record["controls"]==z["controls"] and record["frames"]==z["video"]["frames"]
    for basis in ("requested","actual"):
        group=[r for r in rows("postures.csv") if r["basis"]==basis]
        assert len(group)==4 and sum(int(r["total"]) for r in group)==896
        for r in group:
            original=z["getup"][basis][r["pose"]]
            assert (int(r["timely"]),int(r["total"]))==(original["timely_holds"],original["episodes"])
            assert (r["passed"]=="True")==original["passed"]
        print(basis,[(r["pose"],r["timely"]+"/"+r["total"]) for r in group])
    poses=all(100*int(r["timely"])>=95*int(r["total"]) and r["passed"]=="True" for r in rows("postures.csv"))
    cmd=rows("commands.csv");assert len(cmd)==7
    assert sorted(x for ids in plan["seven_command"]["groups"].values() for x in ids)==list(range(896))
    for r in cmd:
        k=r["command"];admitted=int(r["admitted"])
        assert int(r["assigned"])==len(plan["seven_command"]["groups"][k])==128
        assert admitted==z["command_admission"][k]
        if z["commands"]:
            c=z["commands"][k];o=c["original_command_score"]
            assert len(o["episode_scores"])==admitted and sum(x["success"] for x in o["episode_scores"])==o["successes"]
            assert int(r["complete"])==c["complete"]<=o["successes"]
            assert (r["functional"]=="True")==o["functional_development_pass"]
        print(k,"admitted",admitted,"complete",r["complete"] or "not tested")
    total=sum(int(r["complete"]) for r in cmd) if z["commands"] else None
    assert total==record["complete"]==z["complete"]
    passed=bool(poses and z["controls"]==2125 and z["roll_complete"]>=812 and total is not None and total>=852 and
        all(int(r["complete"])>=122 and r["functional"]=="True" for r in cmd))
    assert passed==record["passed"]==result["passed"]==z["passed_development_gate"]
    print("seed",result["seed"],"seconds",record["seconds"],"landed",record["landed"],"complete",total,"passed",passed)
if __name__=="__main__":main()
