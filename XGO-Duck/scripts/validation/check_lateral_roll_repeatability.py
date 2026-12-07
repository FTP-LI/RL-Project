"""Count repeated gains and losses across both independent replay batches of the second entry."""
import csv,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
def main():
    out=ROOT/"records/reports/roll-entry-lateral-response";out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/"configs/experiments/online_route_with_entry_receipts.json").read_bytes())
    cols={}
    hashes=set()
    for run,stage in (("initial","roll-entry-lateral-median"),("repeat","roll-entry-lateral-response")):
        for arm in ("original-a","original-b","lateral-median"):
            path=ROOT/"records/evaluations"/stage/"selected-repeat"/arm/"result.json"
            result=json.loads(path.read_bytes())
            assert result["steps"]==525 and result["guard"] is None
            hashes.add(result["snapshot_sha256"])
            cols[run,arm]=set(result["admitted"])
    assert len(hashes)==1
    rows=[];summary=[]
    for cmd,ids in cfg["seven_command"]["groups"].items():
        before=len(rows)
        for w in ids:
            triples=[tuple(int(w in cols[run,a]) for a in ("original-a","original-b","lateral-median")) for run in ("initial","repeat")]
            classes=[]
            for a,b,c in triples:
                classes.append("gain" if c>max(a,b) else "loss" if c<min(a,b) else "other")
            rows.append(dict(command=cmd,world=w,initial="".join(map(str,triples[0])),repeat="".join(map(str,triples[1])),
                             initial_comparison=classes[0],repeat_comparison=classes[1]))
        ss=rows[before:]
        shared=lambda tag:[r["world"] for r in ss if r["initial_comparison"]==r["repeat_comparison"]==tag]
        summary.append(dict(command=cmd,initial_admitted=sum(r["initial"][2]=="1" for r in ss),
                            repeat_admitted=sum(r["repeat"][2]=="1" for r in ss),
                            repeatable_gain=len(shared("gain")),repeatable_loss=len(shared("loss")),
                            gained_ids=" ".join(map(str,shared("gain"))),lost_ids=" ".join(map(str,shared("loss")))))
    for name,data in (("two-batch-comparison.csv",rows),("two-batch-commands.csv",summary)):
        with (out/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
    print(summary)

if __name__=="__main__":
    main()
