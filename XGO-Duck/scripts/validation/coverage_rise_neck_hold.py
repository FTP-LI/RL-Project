"""Retrospective eligibility on recorded branches only. No counterfactual outcome scores."""
from pathlib import Path
import csv,io,json,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-hold'
src=out.parent/'rise-wait-floor'
with np.load(src/'before.npz') as z:data=dict(z)
def table(n):
    with (src/n).open(encoding='utf8') as f:return list(csv.DictReader(f))
decisions={(r['role'],int(r['world'])):r for r in table('decisions.csv')}
fixed={152,176,223,297,404,428,439,677}
meta=json.loads((out.parent/'rise-neck-tick/receipt.json').read_bytes())
assert meta['names'][5]=='neck_pitch'
lo=np.float32(meta['limits'][5][0])
rows=[]
for row in table('worlds.csv'):
    if int(row['fixed'])==0:continue
    role=row['role'];w=int(row['world']);j=list(data['roles']).index(role)
    assert w in fixed
    r=dict(role=role,world=w,complete=int(row['complete']),planned=int(row['planned']),k='',waiting='',head='',target='',eligible=0)
    if r['planned']:
        h=list(data['worlds']).index(w)
        event=decisions[role,w]
        assert event['first'] and event['entry']==row['entry']
        k=int(event['first'])+1
        assert 176<=k<400
        target=data['target'][j,k-175,h,5]
        head=bool(data['head'][j,k-176,h])
        # Commands are indexed by their starting state. Earlier entry means
        # the controller already handed off, even if the head later touched.
        waiting=k<int(event['entry'])
        r.update(k=k,waiting=int(waiting),head=int(head),target=float(target),
                 eligible=int(waiting and head and abs(target-lo)<=2e-6))
    else:assert (role,w) not in decisions
    rows.append(r)
assert len(rows)==48
for role in data['roles']:
    group=[r for r in rows if r['role']==role]
    assert {r['world'] for r in group}==fixed
    assert {r['world'] for r in group if r['planned']}=={223,297,439,677}
for a,b in [('selected-first','selected-repeat'),('support-a','support-b'),('floor-a','floor-b')]:
    u,v=[{r['world'] for r in rows if r['role']==g and r['eligible']} for g in [a,b]]
    print(a,sorted(u),b,sorted(v),'both',sorted(u&v))
buf=io.StringIO();writer=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
writer.writeheader();writer.writerows(rows)
f=out/'coverage.csv'
if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert f.read_text(encoding='utf8')==buf.getvalue()
print('Verified 48 historical fixed-case checks under their recorded waiting rules')
