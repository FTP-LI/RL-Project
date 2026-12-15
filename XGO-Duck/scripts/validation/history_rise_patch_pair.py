"""Freeze the age-30 to age-35 trunk check and test against all 48 earlier entries."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,csv,io
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-patch-pair'
src=out.parent/'rise-wait-floor'
def table(f):
    with f.open() as h:return list(csv.DictReader(h))
def checked(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    return f
data=table(src/'decisions.csv')
assert len(data)==len(set((r['role'],r['world']) for r in data))==48
if '--export' in sys.argv:
    node=json.loads((base/'project.json').read_bytes())['goal_execution']['rise_wait_floor']
    ledger=checked(base/node['collection'],node['collection_sha256'])
    info=json.loads(ledger.read_bytes())
    assert not info['reserved_seed_used']
    raw={};files={}
    for role,item in info['branches'].items():
        for ch in item['chunks']:
            if ch['first'] not in (301,401):continue
            f=checked(ledger.parent/role/ch['file'],ch['sha256'])
            files[role+'/'+ch['file']]=ch['sha256']
            with np.load(f) as z:
                for k,q in zip(z['control'],z['quaternion']):raw[role,int(k)]=q
    np.savez_compressed(out/'history.npz',q=[[raw[r['role'],int(r['entry'])+age][int(r['world'])] for age in range(41)] for r in data],
        labels=[(r['role'],r['world'],r['entry']) for r in data],hashes=json.dumps(files))
z=np.load(out/'history.npz')
q=z['q'].astype(float)
assert q.shape==(48,41,4)
assert z['labels'].tolist()==[[r['role'],r['world'],r['entry']] for r in data]
flags=np.load(src/'conditions.npz')
a=flags['arms'].tolist()
w,x,y,u=(q/np.linalg.norm(q,axis=-1,keepdims=True)).transpose(2,0,1)
pitch=np.degrees(np.arcsin(2*(x*u-w*y)))
results=[]
for i,r in enumerate(data):
    label=r['role'];world=int(r['world'])
    ok=flags['flags'][a.index(label),300:450,world]==0
    assert int(ok.sum())==int(r['stable']) and int(ok.all())==int(r['complete'])
    entry=int(r['entry'])
    delta=pitch[i,35]-pitch[i,30]
    results.append(dict(role=label,world=world,group='same_ids' if world in [439,677,223,465] else 'other_ids',
             entry=entry,step30=entry+30,step35=entry+35,angle30=round(pitch[i,30],6),angle35=round(pitch[i,35],6),
             delta=round(delta,6),rising=int(delta>0),stable=int(ok.sum()),complete=int(ok.all()),exception=int((delta>0)!=ok.all())))
buf=io.StringIO()
wr=csv.DictWriter(buf,list(results[0]),lineterminator='\n');wr.writeheader();wr.writerows(results)
f=out/'history.csv'
if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert f.read_text(encoding='utf8')==buf.getvalue()
print('48 handoffs. (rising,complete) by group:')
for group in ['same_ids','other_ids']:
    rr=[r for r in results if r['group']==group]
    print(group,Counter((r['rising'],r['complete']) for r in rr),sorted(set(r['world'] for r in rr)))
print('exceptions',sum(x['exception'] for x in results))
