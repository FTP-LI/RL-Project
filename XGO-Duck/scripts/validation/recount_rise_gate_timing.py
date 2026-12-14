"""Compare clocks on logged trajectories. No counterfactual poses or success predictions."""
from pathlib import Path
import numpy as np,csv,json,hashlib,sys
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-gate-timing'
spec=json.loads((root/'configs/experiments/rise_gate_timing.json').read_bytes())
src=out.parent/spec['source']/'loads.csv'
assert hashlib.sha256(src.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==spec['loads_lf_sha256']
with src.open() as stream:rows=list(csv.DictReader(stream))
with np.load(out/'signals.npz') as z:d=dict(z)
def angle(g):return np.degrees(np.arccos(np.clip(-g[:,2]/np.linalg.norm(g,axis=1),-1,1)))
def save(name,actual):
    path=out/name
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(actual[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(actual)
    with path.open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in actual]
events=[];support=[];mismatches=[]
assert len(rows)==3030 and len(set(zip(d['role'],d['world'])))==30
for i,(arm,w) in enumerate(zip(d['role'],d['world'])):
    trace=[r for r in rows if r['role']==arm and int(r['world'])==w]
    k=np.array([int(r['k']) for r in trace])
    np.testing.assert_array_equal(k,np.arange(330,431))
    def col(field):return np.array([float(r[field]) for r in trace])
    foot=np.minimum(col('left_bw'),col('right_bw'))>=spec['foot_bw']
    for key in ('fresh','scored'):
        yes=d[key][i].all(axis=-1)
        support.append(dict(role=arm,world=w,signal=key,both=int(yes.sum()),loaded=int(foot.sum()),
            contact_without_load=int((yes&~foot).sum()),load_without_contact=int((foot&~yes).sum())))
        for j in np.flatnonzero(yes!=foot):
            mismatches.append(dict(role=arm,world=w,k=k[j],signal=key,contact=int(yes[j]),left=trace[j]['left_bw'],right=trace[j]['right_bw']))
    v=d['gravity'][i];q=d['quat'][i]
    real=np.degrees(np.arccos(np.clip(1-2*np.square(q[:,1:3]).sum(1),-1,1)))
    instant=angle(v[4:]);avg=angle(np.stack([v[t:t+5].mean(0) for t in range(101)]))
    np.testing.assert_allclose(instant,col('observed_tilt'),atol=.002,rtol=0)
    if not trace[0]['eligible']:continue
    first=int(trace[0]['eligible'])
    ok=(k>=first)&col('ready').astype(bool)
    assert k[ok][0]==first and foot[ok].all()
    def start(z):
        indices=k[ok&(z<=spec['limit_deg'])]
        return int(indices[0]) if len(indices) else ''
    events.append(dict(role=arm,world=w,eligible=first,entry=trace[0]['entry'],true=start(real),single=start(instant),mean=start(avg)))
save('timing.csv',events);save('support.csv',support);save('mismatch.csv',mismatches)
for role in sorted(set(d['role'])):
    e=[r for r in events if r['role']==role];assert len(e)==8
    for key in ('single','mean'):
        delta=[(r[key]-r['true']) for r in e if r[key]!='' and r['true']!='']
        print(role,key,'earlier/same/later/no pair',sum(x<0 for x in delta),delta.count(0),sum(x>0 for x in delta),len(e)-len(delta),delta)
    for key in ('fresh','scored'):
        a=[r for r in support if r['role']==role and r['signal']==key]
        print(role,key,[sum(r[t] for r in a) for t in ('both','loaded','contact_without_load','load_without_contact')])
print('Verified',len(events),'eligibility windows and',len(rows),'paired foot readings')
