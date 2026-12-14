"""Compare single-step counterfactuals with paired score changes. Do not add deltas across time."""
from pathlib import Path
import numpy as np,csv,sys,json
out=Path(__file__).resolve().parents[2]/'records/reports/stand-velocity-counts'
def data(file):
    with np.load(out/file) as a:return dict(a)
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
def check(name,rows):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    assert read(name)==[{k:str(v) for k,v in r.items()} for r in rows]
b=data('blend.npz');z=data('inputs.npz')
rows=read('gate.csv')
ts=data('handoff-traces.npz');arms=ts['roles'].tolist()
scores=read('worlds.csv')
hold=read('focus.csv')
mask=data('conditions.npz');assert len(scores)==3*896
scores={(r['role'],int(r['world'])):int(r['complete']) for r in scores}
packets=[];groups=[];cases=[]
for j,w in enumerate(ts['worlds']):
    state=[scores[r,w] for r in arms]
    e=[next(u for u in hold if u['role']==r and int(u['world'])==w) for r in arms]
    for i,r in enumerate(arms):
        block=mask['flags'][i,300:450,w]
        assert (block==0).sum()==int(e[i]['stable_controls'])
        fail=np.flatnonzero(block)
        cases.append(dict(role=r,world=w,entry=e[i]['entry'],complete=state[i],stable=int((block==0).sum()),
            first_miss=401+int(fail[0]) if len(fail) else '',
            first_checks='|'.join(str(name) for n,name in enumerate(mask['conditions']) if len(fail) and block[fail[0]]&(1<<n))))
    ids=[i for i,t in enumerate(rows) if t['role']==arms[-1] and int(t['world'])==w]
    if not ids:continue
    assert len(ids)==25
    sample=[]
    for n in ids:
        k=int(rows[n]['k']);before,plan,stand,sent,delivered,unmodified=b['pack'][n]
        obs=abs(z['used'][n]-z['native'][n,20:34])
        net=abs(z['shadow'][n]-z['output'][n])
        diff=abs(delivered.astype(float)-unmodified)
        np.testing.assert_allclose(ts['u'][2,k-341,j],delivered,atol=1e-7,rtol=0)
        assert abs(diff.max()-float(rows[n]['delta']))<1e-7
        sample.append(dict(world=w,k=k,offset=int(rows[n]['offset']),input_max=round(float(obs.max()),8),
            network_max=round(float(net.max()),8),delivered_max=round(float(diff.max()),8),
            joint=str(b['names'][diff.argmax()]),changed=int((diff>2e-5).sum())))
    packets.extend(sample)
    hit=[r for r in sample if r['changed']]
    peak=max(sample,key=lambda r:r['delivered_max'])
    groups.append(dict(world=w,first=hit[0]['k'] if hit else '',changed_packets=len(hit),
        changed_channels=sum(r['changed'] for r in sample),peak=peak['delivered_max'],peak_k=peak['k'],joint=peak['joint'],
        first_pass=state[0],repeat_pass=state[1],counts_pass=state[2]))
check('packets.csv',packets);check('effects.csv',groups);check('cases.csv',cases)
all_diffs=[]
for w in range(896):
    a,b1,c=[scores[n,w] for n in arms]
    if a==b1==c:continue
    all_diffs.append(dict(world=w,first=a,repeat=b1,counts=c,feedback=int(any(r['world']==w for r in groups))))
if all_diffs:check('differences.csv',all_diffs)
print('Verified',len(groups),'handoffs',len(packets),'packets',sum(r['changed'] for r in packets),'changed channels',len(all_diffs),'unmatched outcomes')
