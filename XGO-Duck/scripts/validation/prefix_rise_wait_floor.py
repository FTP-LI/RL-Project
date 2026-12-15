"""Check divergence before the first eligible handoff. Observations only, no new steps."""
from pathlib import Path
import sys, numpy as np, json, csv, io, hashlib
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-wait-floor'
order=['selected-first','selected-repeat','support-a','floor-a','floor-b','support-b']
ids=[346,297,439,677,223,352]
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import window,motor,verified,read
    node=read(root/'project.json')['goal_execution']['rise_wait_floor']
    f=verified(root/node['collection'],node['collection_sha256'])
    capture=read(f)
    states=[]
    for arm in order:
        b=capture['branches'][arm];folder=f.parent/arm
        a=window(folder,b,176,400)
        sent,_=motor(folder,b)
        # Target k acts on the state at k to produce the next state.
        states.append(dict(rate=a['angular_velocity'][:,ids],head=a['head_contact'][:,ids],
                           feet=a['original_feet'][:,ids],target=sent[75:301,ids]))
    np.savez_compressed(out/'before.npz',roles=order,worlds=ids,
                        **{k:np.stack([r[k] for r in states]) for k in states[0]})
with np.load(out/'before.npz') as z:
    np.testing.assert_array_equal(z['worlds'],ids)
    np.testing.assert_array_equal(z['roles'],order)
    data=dict(z)
for v in data['target']:
    np.testing.assert_array_equal(v[0],data['target'][0,0])
with (out/'decisions.csv').open() as f:entries={(r['role'],int(r['world'])):r for r in csv.DictReader(f)}
def first(mask,start):
    diff=np.flatnonzero(mask)
    return int(diff[0])+start if len(diff) else ''
rows=[]
for left,right in [(0,1),(2,5),(3,4),(2,3),(5,4),(0,3),(1,4)]:
    for j,w in enumerate(ids):
        if (order[left],w) not in entries or (order[right],w) not in entries:continue
        a,b=[entries[order[t],w] for t in (left,right)]
        k=min(int(a['first']),int(b['first']))
        cmd=abs(data['target'][left,:,j]-data['target'][right,:,j]).max(-1)
        rate=abs(data['rate'][left,:,j]-data['rate'][right,:,j]).max(-1)
        feet=(data['feet'][left,:,j]!=data['feet'][right,:,j]).any(-1)
        head=(data['head'][left,:,j]!=data['head'][right,:,j])
        early=first(feet|head,176)
        rows.append(dict(world=w,arm_a=order[left],arm_b=order[right],eligible_a=a['first'],eligible_b=b['first'],
            first_foot=first(feet,176),first_head=first(head,176),first_rate=first(rate>.05,176),
            first_target=first(cmd>2e-5,175),contacts_before=int(bool(early and early<k)),
            target_before=int(bool(np.any(cmd[:k-175]>2e-5))),max_before=float(cmd[:k-175].max())))
buf=io.StringIO()
writer=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
writer.writeheader();writer.writerows(rows)
if '--write' in sys.argv:(out/'prefix.csv').write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert (out/'prefix.csv').read_text(encoding='utf8')==buf.getvalue()
print('Paired prefixes',len(rows),'early head or foot differences',sum(r['contacts_before'] for r in rows))
