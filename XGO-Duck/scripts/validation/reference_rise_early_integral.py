"""Separate fixed-panel restorations from the broader nominal-friction reference."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-early-integral'
def get(folder):
    with (out.parent/folder/'worlds.csv').open() as f:return list(csv.DictReader(f))
arms=['selected-first','selected-repeat','early-integral']
a,b=get('accepted-route-nominal'),get(out.name)
fixed=sorted({int(r['world']) for r in b if int(r['fixed'])})
assert fixed==[152,176,223,297,404,428,439,677]
with (out/'early.csv').open() as f:
    triggered={int(r['world']) for r in csv.DictReader(f) if int(r['effective'])}
results=[]
for w in fixed:
    refs=[next(x for x in a if x['role']==role and int(x['world'])==w and x['friction']=='1.0') for role in arms[:2]]
    live=[next(x for x in b if x['role']==role and int(x['world'])==w) for role in arms]
    prev=[int(x['rise'])*int(x['pre_roll']) for x in refs]
    cur=[int(x['complete']) for x in live]
    available=not any(cur[:2]) and w in triggered
    recovered=available and bool(cur[-1])
    results.append(dict(world=w,reference_a=prev[0],reference_b=prev[1],repeat_a=cur[0],repeat_b=cur[1],candidate=cur[2],
        triggered=int(w in triggered),recoverable=int(available),paired_recovery=int(recovered),
        also_missing_both_references=int(not any(prev)),recovered_vs_all=int(recovered and not any(prev))))
with (out/'fixed.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
    wr.writeheader()
    wr.writerows(results)
for key in ('recoverable','paired_recovery','also_missing_both_references','recovered_vs_all'):
    print(key,[x['world'] for x in results if x[key]])
