"""Recheck both causal triggers and slew room on the recorded left-hip trials."""
from pathlib import Path
import hashlib,json,io,csv,sys
import numpy as np

out=Path(__file__).resolve().parents[2]/'records/reports/rise-right-pitch-response'
src=out.parent/'rise-pitch-repeat'
def emit(name,rows):
    b=io.StringIO()
    writer=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(b.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==b.getvalue()
def rate(obs):
    o=obs.astype(float)
    return float(-o[:3]@o[3:6]/np.linalg.norm(o[3:6]))
def support(head,bw):
    return not bool(head) and min(bw[1:])>=.1
def room(old,cmd,limits):
    return (cmd-max(old-.04,limits[0]),min(old+.04,limits[1])-cmd)
if __name__=='__main__':
    m=json.loads((src/'receipt.json').read_bytes())
    assert hashlib.sha256((src/'states.npz').read_bytes()).hexdigest()==m['packet_hash']
    i=m['worlds'].index(297)
    with np.load(src/'states.npz') as z:d=dict(z)
    rows=[]
    for j,r in enumerate(m['order']):
        if not r.startswith('pitch'):continue
        armed=False;phase=0
        for k in range(385,416):
            t=k-349
            omega=rate(d['obs'][j,t,i]);armed|=omega>1
            if not (armed and support(d['head'][j,t,i],d['loads'][j,t,i])):continue
            if phase==2 or omega>=(-.6,-1.6)[phase]:continue
            phase+=1
            old=float(d['prev'][j,t,i,11]);cmd=float(d['target'][j,t,i,11])
            minus,plus=room(old,cmd,d['limits'][11])
            rows.append(dict(role=r,phase=phase,k=k,estimate=omega,prev=old,normal=cmd,
                negative_room=minus,positive_room=plus,can_decrease=int(minus>=.02),can_increase=int(plus>=.02)))
    emit('preview.csv',rows)
    print('Recorded triggers',len(rows),'can decrease',sum(x['can_decrease'] for x in rows),'can increase',sum(x['can_increase'] for x in rows))
