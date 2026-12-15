"""Check when changing the configured minimum can actually change a decision."""
from pathlib import Path
import csv,hashlib,io,json,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-load-timing'
meta=json.loads((out/'receipt.json').read_bytes())
def emit(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
rows=[];summaries=[];solves=[]
with (out/'motion.csv').open() as f:motion={(v['tag'],v['arm'],int(v['k'])):v for v in csv.DictReader(f)}
for tag,snap in meta['snapshots'].items():
    if snap['wait']!=3:continue
    path=out/(tag+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(path) as f:z=dict(f)
    start=snap['clock'];order=snap['order']
    for j,arm in enumerate(order):
        if arm.startswith('original'):continue
        gravity=z['obs'][j,:10,3:6].astype(float)
        angles=np.degrees(np.arccos(np.clip(-gravity[:,2]/np.linalg.norm(gravity,axis=1),-1,1)))
        # Identical decisions up to the first reachable difference. No extrapolation beyond that tick.
        possible=[]
        for age in range(10):
            k=start+age;row=motion[tag,arm,k]
            if 1<=age<3 and int(row['ready']) and not possible:possible.append(k)
            rows.append(dict(tag=tag,arm=arm,k=k,age=age,observed_tilt=round(angles[age],6),
                    actual_tilt=round(float(row['tilt']),6),head=int(z['head'][j,age]),head_bw=z['loads'][j,age,0],
                    blocked=row['blocked'],ready=row['ready'],entry=row['entry']))
        summaries.append(dict(tag=tag,arm=arm,earliest_wait_difference=possible[0] if possible else '',
                     entry=meta['arms'][tag+'-'+arm]['entry']))
    a,b=[order.index('alternate-'+suffix) for suffix in 'ab']
    for n,t in enumerate(z['ticks'][a,:50]):
        x,y=z['sub'][[a,b],n]
        gap=abs(z['received'][a,t-start]-z['received'][b,t-start])
        solves.append(dict(tag=tag,k=t,end_ms=4*(n+1),a_head=x[47],b_head=y[47],a_left=x[48],b_left=y[48],
             a_right=x[49],b_right=y[49],max_command_delta=gap.max(),head_positive_diff=int((x[47]>0)!=(y[47]>0))))
emit('opportunities.csv',summaries);emit('guard.csv',rows);emit('repeat.csv',solves)
print('Reconciled',len(summaries),'handoffs and',len(solves),'paired solver steps.')
