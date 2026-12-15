"""Compare both repeats without averaging away an overlap."""
import csv,io,sys
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-ready-alignment'
with (out/'aligned.csv').open() as f:
    rows=list(csv.DictReader(f))
evidence=[]
for tag in ('439','677','223','465'):
    for zero in ('ready_age','entry_age'):
        for key in ('knee_error','right','rate','elevation'):
            seq=[]
            for age in range(31):
                orig,wait=[[float(x[key]) for x in rows if x['role'].startswith(t) and x['world']==tag and int(x[zero])==age] for t in ('selected','support')]
                assert len(orig)==len(wait)==2
                gap=max(0,min(wait)-max(orig))+min(0,max(wait)-min(orig))
                seq.append(gap)
                evidence.append(dict(tag=tag,zero=zero,field=key,age=age,original_min=min(orig),original_max=max(orig),
                    waited_min=min(wait),waited_max=max(wait),gap=round(gap,8)))
            if key=='elevation':
                print(tag,zero,'first age higher through 30:',next((i for i in range(31) if min(seq[i:])>0),None))
buf=io.StringIO();w=csv.DictWriter(buf,list(evidence[0]),lineterminator='\n')
w.writeheader();w.writerows(evidence)
f=out/'ranges.csv'
if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert f.read_text(encoding='utf8')==buf.getvalue()
print('Verified',len(evidence),'repeat comparisons.')
