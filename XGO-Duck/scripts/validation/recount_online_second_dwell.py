"""Recount the 3-second holds, stage losses and command thresholds using standard Python only."""
import csv
import json
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]/"records/reports/online-second-dwell-route"

def rows(name):
    with (BASE/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))

def recount():
    traces=rows("focus-trace.csv")
    summary=rows("focus.csv")
    assert len(summary)==6 and len(traces)==3000
    for row in summary:
        part=[r for r in traces if (r["role"],r["world"])==(row["role"],row["world"])]
        assert [int(r["control"]) for r in part]==list(range(101,601))
        bad=[int(r["control"]) for r in part if int(r["control"])<=550 and not int(r["stable"])]
        ms=20*(550-max(bad,default=100))
        assert int(row["stable_through_550_ms"])==ms and int(row["hold150"])==(ms>=3000)
        print(row["role"],row["world"],"skip_ms",row["skip_ms"],"stable_ms",ms,"roll",row["roll600"])
    checks=json.loads((BASE/"clip-check.json").read_bytes())
    assert len(checks)==2
    for record in checks:
        role=record["role"]
        postures=[p for p in rows("postures.csv") if p["role"]==role]
        assert len(postures)==8
        for key in ("requested","actual"):
            assert sum(int(p["episodes"]) for p in postures if p["basis"]==key)==896
        pose_ok=all(int(p["timely_holds"])*100>=95*int(p["episodes"]) and p["passed"]=="True" for p in postures)
        commands=[p for p in rows("commands.csv") if p["role"]==role]
        losses=[p for p in rows("admission-losses.csv") if p["role"]==role]
        assert len(commands)==len(losses)==7
        for cmd in commands:
            loss,=[r for r in losses if r["command"]==cmd["command"]]
            assert int(loss["entered_command"])==int(cmd["admitted"])
            assert int(loss["missed_before_roll"])+int(loss["rolled_without_command_entry"])+int(cmd["admitted"])==128
        entered=sum(int(p["admitted"]) for p in commands)
        gaps={p["command"]:122-int(p["admitted"]) for p in commands if int(p["admitted"])<122}
        complete=sum(int(p["complete"]) for p in commands) if all(p["complete"] for p in commands) else None
        passed=pose_ok and record["landed"]>=812 and not gaps and complete is not None and complete>=852 and all(int(p["complete"])>=122 for p in commands)
        assert not record["passed"] or passed
        print(role,"poses",pose_ok,"landed",record["landed"],"admitted",entered,"gaps",gaps,"complete",complete,"official_score",record["passed"])
if __name__=="__main__":recount()
