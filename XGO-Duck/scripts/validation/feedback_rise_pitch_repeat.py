"""Check whether the current right hip pitch feedback observes the dominant rotation."""
from pathlib import Path
import csv,json,hashlib,io,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-repeat'
trial=out.parent.parent/'experiments/rise-pitch-guard/parameters.json'
plan=json.loads(trial.read_bytes())
meta=json.loads((out/'receipt.json').read_bytes())
assert hashlib.sha256((out/'states.npz').read_bytes()).hexdigest()==meta['packet_hash']
with np.load(out/'states.npz') as z:d=dict(z)
h=plan['walking']['joint_names'].index('right_hip_pitch')
home=np.float32(plan['policy_home']['stand-and-base'][h])
i=meta['worlds'].index(297)
with (out/'axes.csv').open() as f:axes={(v['role'],int(v['k'])):v for v in csv.DictReader(f)}
rows=[]
for j,r in enumerate(meta['order']):
    for k in range(385,416):
        t=k-meta['snapshot']['clock']
        assert d['offset'][j,t,i]>=24
        o=d['obs'][j,t,i].astype(float)
        # These unit vectors are orthogonal. Their scalar products are different observations.
        direction=np.array([0.,-o[5],o[4]])/np.hypot(o[4],o[5])
        up=-o[3:6]/np.linalg.norm(o[3:6])
        assert abs(direction@up)<1e-10
        rate=direction@o[:3];est=up@o[:3]
        actual=float(axes[r,k]['vertical'])
        enabled=not d['head'][j,t,i] and min(d['loads'][j,t,i,1:])>=.1
        bias=-np.sign(rate)*min(.04,.02*max(0,abs(rate)-.30)) if enabled else 0.
        old=float(d['prev'][j,t,i,h])
        def clip(v):return old+np.clip(np.clip(v,*d['limits'][h])-old,-.04,.04)
        nominal=clip(float(home+d['policy'][j,t,i,h]))
        expected=clip(nominal+bias)
        sent=float(d['received'][j,t,i,h])
        assert abs(sent-expected)<2e-5,(r,k,sent,expected)
        rows.append(dict(role=r,k=k,actual=actual,estimated=est,feedback=rate,enabled=int(enabled),before=nominal,
            requested=bias,sent=sent,delivered=sent-nominal,error=abs(sent-expected)))
buf=io.StringIO()
w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
w.writeheader();w.writerows(rows)
if '--write' in sys.argv:(out/'feedback.csv').write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert (out/'feedback.csv').read_text(encoding='utf8')==buf.getvalue()
pick=[v for v in rows if v['role'].startswith('pitch') and v['k']>=401 and abs(v['actual'])>1]
print('Rows',len(rows),'max output error',max(v['error'] for v in rows))
print('Pitch vertical >1 within 401-415',len(pick),'enabled',sum(v['enabled'] for v in pick),
      'requested',sum(abs(v['requested'])>2e-5 for v in pick),'effective',sum(abs(v['delivered'])>2e-5 for v in pick))
print('Max estimation error on 248 steps',max(abs(v['actual']-v['estimated']) for v in rows))
