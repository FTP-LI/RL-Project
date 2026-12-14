"""Read-only sensitivity of rise scores to cached versus refreshed foot contacts.

Export needs verified local recorder files. Public checks only use the compact packet
and the unmodified trial tables. Never substitutes a contact in control or acceptance.
"""
from pathlib import Path
import csv, hashlib, io, json, sys
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-contact-clock'
trial=out.parent/'rise-pitch-guard'
packet=out/'endpoint.npz'
def table(name):
    with (trial/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def compare(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    if '--write' in sys.argv:(out/name).write_bytes(buf.getvalue().encode())
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
with np.load(trial/'conditions.npz') as z:
    scores=z['flags']
    roles=z['arms'].tolist()
    roll=z['roll'].astype(bool)
    assert z['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
assert scores.shape==(3,450,896)
if '--export' in sys.argv:
    goals=json.loads((base/'project.json').read_bytes())['goal_execution']
    def verified(path,sha):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        return path
    def extract(key,role,lo,hi):
        g=goals[key]
        src=verified(base/g['collection'],g['collection_sha256'])
        digest=json.loads(src.read_bytes())['branches'][role]['contact_sha256']
        with np.load(verified(src.parent/role/'endpoint-contact.npz',digest)) as z:
            span=slice(lo,hi+1)
            assert np.array_equal(z['control'][span],np.arange(lo,hi+1))
            assert np.array_equal(z['substep'][span],5*z['control'][span])
            points=z['constraint_points'][span,:,2:]
            assert points.min()>=0 and points.max()<256
            return [z['cached'][span,:,2:],z['fresh'][span,:,2:],points.astype('u1'),z['cache_valid'][span,2]]
    # Both repeats use the verified seed trajectory through control 175.
    pre=extract('rise_nominal_reserve',roles[0],101,175)
    arrays=[list(map(np.concatenate,zip(pre,extract('rise_pitch_guard',r,176,550)))) for r in roles]
    np.savez_compressed(packet,**dict(zip(['cached','fresh','points','valid'],map(np.stack,zip(*arrays)))))
with np.load(packet) as z:
    old,new,points,valid=[z[v] for v in ('cached','fresh','points','valid')]
assert old.shape==new.shape==points.shape==(3,450,896,2)
assert valid.shape==(3,450)
assert np.array_equal(old,(scores[...,None]&np.array([8,16]))==0)
assert np.array_equal(new,points>0)
assert (old[~valid]==new[~valid]).all()
# Change only the two contact flags on the recorded path. No action replay here.
replaced=(scores&231)|((~new[...,0]).astype('u1')*8)|((~new[...,1]).astype('u1')*16)
def stats(x):
    ok=x==0
    sums=np.pad(ok.cumsum(axis=1),((0,0),(1,0),(0,0)))
    timely=(sums[:,150:]-sums[:,:-150]==150).any(axis=1)
    n=ok[:,-150:].sum(axis=1)
    return timely,n,timely&(n==150)&roll
a,n,b=stats(scores)
u,m,v=stats(replaced)
world={(row['role'],int(row['world'])):row for row in table('worlds.csv')}
summaries=[]
for i,r in enumerate(roles):
    for w in range(896):
        row=world[r,w]
        assert list(map(int,[row[k] for k in ('timely','terminal','complete')]))==[a[i,w],n[i,w]==150,b[i,w]]
    summaries.append(dict(role=r,foot_samples=old[i].size,missing_cached=(~old[i]&new[i]).sum(),
        missing_fresh=(old[i]&~new[i]).sum(),stable_steps_changed=((scores[i]==0)!=(replaced[i]==0)).sum(),
        timely_changed=(a[i]!=u[i]).sum(),terminal_changed=((n[i]==150)!=(m[i]==150)).sum(),
        original=b[i].sum(),sensitivity=v[i].sum(),gains=(~b[i]&v[i]).sum(),losses=(b[i]&~v[i]).sum()))
compare('summary.csv',summaries)
rows={(row['role'],int(row['world']),int(row['k'])):row for row in table('motion.csv')}
times=[]
meters=[]
loads=table('loads.csv')
seen=set()
for i,r in enumerate(roles):
    count=disagree=positive_no_contact=0
    for rec in loads:
        if rec['role']!=r:continue
        w,k=int(rec['world']),int(rec['k'])
        t=k-101
        key=(r,w,k)
        assert key not in seen and 330<=k<=430
        seen.add(key)
        row=rows.get(key)
        assert (row is None)==(w in (235,836))
        if row:assert abs(float(row['speed_rad_s'])-float(rec['body_speed']))<1e-5
        for j,foot in enumerate(['left','right']):
            if row:assert int(row[foot])==old[i,t,w,j] and int(row[foot+'_fresh'])==new[i,t,w,j]
            count+=1
            disagree+=int(old[i,t,w,j]!=new[i,t,w,j])
            positive_no_contact+=int(float(rec[foot+'_bw'])>=.01 and not new[i,t,w,j])
        if i==2 and w==297 and 401<=k<=420:
            times.append(dict(k=k,speed=row['speed_rad_s'],left=row['left'],left_fresh=row['left_fresh'],
                left_points=points[i,t,w,0],left_bw=rec['left_bw'],right=row['right'],right_fresh=row['right_fresh'],
                right_points=points[i,t,w,1],right_bw=rec['right_bw'],cached_valid=int(valid[i,t]),
                original_mask=scores[i,t,w],sensitivity_mask=replaced[i,t,w]))
    assert count==2020
    meters.append(dict(role=r,foot_samples=count,disagree=disagree,load_without_fresh=positive_no_contact))
assert len(seen)==3030 and len(times)==20
compare('meters.csv',meters)
compare('steps.csv',times)
entries={(row['role'],int(row['world'])):row for row in table('handoff.csv')}
group=[]
for row in table('focus.csv'):
    r,w=row['role'],int(row['world'])
    if w not in (297,677,167,439,346):continue
    i=roles.index(r)
    e=entries[r,w]
    assert int(row['stable_controls'])==n[i,w]
    group.append(dict(role=r,world=w,entry=e['entry'],test=e['test_k'],changed=e['effective'],
        first_target_difference=row['first_target_difference'],first_speed_over_one=next(
        (k for k in range(401,551) if scores[i,k-101,w]&2),''),
        original_stable=n[i,w],sensitivity_stable=m[i,w],admitted=int(roll[i,w])))
compare('scenes.csv',group)
print('Verified',old.size,'foot readouts,',len(seen),'load packets,',len(group),'scene summaries')
