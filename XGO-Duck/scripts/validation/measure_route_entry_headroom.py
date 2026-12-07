"""Count before-roll eligibility by the actual seven fixed command assignments, without predicting later performance."""
import csv
import json
from pathlib import Path


def main():
    root=Path.cwd()
    out=root/"records/reports/getup-blend-end-tilt"
    rows=[]
    for name in ("getup-pitch-hold-development","getup-first-pitch-packet","getup-blend-end-tilt"):
        cfg=json.loads((root/"records/evaluations"/name/"protocol.json").read_bytes())
        groups=cfg["seven_command"]["groups"]
        ids=sum((list(ids) for ids in groups.values()),[])
        assert len(ids)==len(set(ids))==896 and all(len(ws)==128 for ws in groups.values())
        with (root/"records/reports"/name/"world-results.csv").open() as f:scores=list(csv.DictReader(f))
        by={(r["role"],int(r["world"])):r for r in scores}
        for role in sorted(set(r["role"] for r in scores)):
            for cmd,ws in groups.items():
                selected=[by[role,w] for w in ws]
                entered=sum(int(r["roll_entry"]) for r in selected)
                complete=sum(int(r["complete"]) for r in selected)
                assert complete<=entered
                rows.append(dict(stage=name,role=role,command=cmd,assigned=len(ws),entered_roll=entered,
                                 qualified_getup_and_entry=complete,room_above_122=complete-122,
                                 missing_qualified=" ".join(r["world"] for r in selected if not int(r["complete"]))))
    with (out/"route-entry-headroom.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("Scored",len(rows),"branch-command groups")
    print([r for r in rows if r["stage"]=="getup-blend-end-tilt" and r["role"]=="blend-end-tilt" and r["command"] in ("stand","strafe-left")])


if __name__=="__main__":
    main()
