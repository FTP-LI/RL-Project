"""Reconstruct support windows by elapsed control and compare measurements at matched offsets."""
import csv,io,sys
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-wait'
with (out/'loads.csv').open() as f:r=list(csv.DictReader(f))
with (out/'focus.csv').open() as f:focus={(z['role'],int(z['world'])):z for z in csv.DictReader(f)}
windows=[]
for w in [297,439,677]:
    for arm in ['selected-first','selected-repeat','entry-wait']:
        trace=[z for z in r if int(z['world'])==w and z['role']==arm]
        assert trace and trace[0]['entry']
        k=int(trace[0]['entry']);first=int(trace[0]['eligible'])
        for label,lo,hi in [('before',k-4,k-1),('handoff',k,k),('blend',k,k+24),('after',k+25,k+45),('scoring',401,410)]:
            seq=[z for z in trace if lo<=int(z['k'])<=hi]
            assert len(seq)==hi-lo+1
            left=[float(z['left_bw']) for z in seq]
            right=[float(z['right_bw']) for z in seq]
            weaker=[min(l,h) for l,h in zip(left,right)]
            peak=max(seq,key=lambda z:float(z['body_speed']))
            start,end=seq[0],seq[-1]
            windows.append(dict(world=w,role=arm,window=label,eligible=first,entry=k,begin=lo,end=hi,wait_ms=20*(k-first),
                left_min=round(min(left),6),right_min=round(min(right),6),head_max=round(max(float(z['head_bw']) for z in seq),6),
                first_low=next((z['k'] for z,val in zip(seq,weaker) if val<.10),''),
                low_count=sum(a<.10 for a in weaker),max_speed=round(float(peak['body_speed']),6),peak_step=peak['k'],
                hip_change=round(float(end['hip_target'])-float(start['hip_target']),6),
                min_knee_rate=round(min(float(z['knee_speed']) for z in seq),6),hold_score=focus[arm,w]['stable_controls']))
buf=io.StringIO();wr=csv.DictWriter(buf,fieldnames=windows[0],lineterminator='\n')
wr.writeheader();wr.writerows(windows)
if '--generate' in sys.argv:(out/'windows.csv').write_bytes(buf.getvalue().encode())
else:assert (out/'windows.csv').read_text()==buf.getvalue()
for x in windows:
    if x['role']=='entry-wait' and x['window']=='blend':
        print(x['world'],x['entry'],x['left_min'],x['right_min'],x['low_count'],x['hold_score'])
print('Verified',len(windows),'support windows')
