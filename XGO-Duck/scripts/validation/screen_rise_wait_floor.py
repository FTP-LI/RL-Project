"""Freeze and verify the causal observation rule against archived paths before any new run."""
import csv,io,sys,json
from pathlib import Path
base=Path(__file__).resolve().parents[2]
reports=base/'records/reports'
out=reports/'rise-wait-floor'
def rows(file):
    with file.open(encoding='utf8') as f:return list(csv.DictReader(f))
def encode(result):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,list(result[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)
    return buf.getvalue()
data=[]
for stage in ['rise-entry-wait','rise-support-delay','rise-knee-clock','rise-pitch-guard','support-delay-route']:
    seq=rows(reports/stage/'loads.csv')
    by={(r['role'],r['world'],int(r['k'])):r for r in seq}
    assert len(by)==len(seq)
    for (arm,w,k),r in by.items():
        if str(k)!=r['eligible']:continue
        five=[by[arm,w,t] for t in range(k-4,k+1)]
        angle=[float(x['observed_tilt']) for x in five[-3:]]
        minimum=min(float(x[a]) for x in five for a in ['left_bw','right_bw'])
        delay=4 if minimum>=.4 else 1
        data.append(dict(source=stage,role=arm,world=w,first=k,entry=r['entry'],
            tilt_minus2=angle[0],tilt_minus1=angle[1],tilt_now=angle[2],
            minimum=minimum,base_delay=delay,proposed_delay=delay if min(angle)>15 else 0))
target=out/'screen.csv'
if '--write' in sys.argv:target.write_text(encode(data),encoding='utf8',newline='\n')
assert target.read_text(encoding='utf8')==encode(data)
for w in ['346','352','297','439','677']:
    group=[x for x in data if x['world']==w]
    print(w,'would keep wait',sum(x['proposed_delay']>0 for x in group),'of',len(group))
print('Checked',len(data),'historical decision points, no future states used')
