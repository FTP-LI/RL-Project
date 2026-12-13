"""Recheck the three paired tests with the Python standard library."""
from pathlib import Path
import csv,json,math
root=Path(__file__).resolve().parents[2]
folder=root/"records/reports/getup-second-dwell-training"

def review():
    with (folder/"matched.csv").open(encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
    assert len(rows)==8
    a={r["label"]:r for r in rows}
    for r in rows:
        assert int(r["worlds"])==1536 and int(r["step_count"])==156
        per=json.loads(r["entry_hold150"])
        assert len(per)==6 and all(0<=n<=256 for n in per)
        assert sum(per)==int(r["hold150"]) and float(r["motor_error"])<1e-5
    parent=max(int(a[n]["hold150"]) for n in ("parent","parent-repeat"))
    results=[]
    for s in (6271,6272,6273):
        c,t=[a[f"{role}-{s}"] for role in ("control","candidate")]
        delta=float(t["over_mean"])-float(c["over_mean"])
        gain=int(t["hold150"])-int(c["hold150"])
        assert math.isfinite(delta)
        results.append(dict(seed=s,hold_change=gain,overspeed_change=delta,
                       passed=gain>0 and int(t["hold150"])>parent and delta<0))
    return dict(best_parent=parent,results=results,replace=all(r["passed"] for r in results))

if __name__=="__main__":
    print(json.dumps(review(),indent=2))
