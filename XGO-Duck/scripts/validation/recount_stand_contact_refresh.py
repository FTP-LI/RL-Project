"""Check refresh-level contact discrepancies against the unchanged 150-frame scoring masks."""
import csv,hashlib,io,json,sys,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/stand-contact-refresh'
spec=json.loads((root/'configs/experiments/stand_contact_refresh.json').read_bytes())
source=out.parent/spec['query'];imu=out.parent/'stand-imu-shift'
def sha(f):
    data=f.read_bytes()
    return hashlib.sha256(data if f.suffix=='.npz' else data.replace(b'\r\n',b'\n')).hexdigest()
for f,h in spec['sources'].items():assert sha(root/f)==h,f
def save(file,rows):
    buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/file).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/file).read_text(encoding='utf8')==buf.getvalue()
def read(f):
    with f.open() as fp:return list(csv.DictReader(fp))
roles=spec['roles']
file=out/'feet.npz'
if '--export' in sys.argv:
    raw=root/'records/evaluations'/spec['query']
    data=json.loads((raw/'collection.json').read_bytes())
    assert sha(raw/'collection.json')==json.loads((root/'project.json').read_bytes())['goal_execution']['rise_wait_floor']['collection_sha256']
    arrays=[]
    for role in roles:
        src=raw/role/'endpoint-contact.npz'
        assert sha(src)==data['branches'][role]['contact_sha256']
        with np.load(src) as z:
            np.testing.assert_array_equal(z['control'][401:551],np.arange(401,551))
            a=z['cached'][401:551,:,2:]
            b=z['fresh'][401:551,:,2:]
            c=z['constraint_points'][401:551,:,2:]
            assert c.min()>=0 and c.max()<255
            arrays.append((a,b,c.astype('uint8')))
    np.savez_compressed(file,roles=roles,**{k:np.stack(v) for k,v in zip(('cached','fresh','points'),zip(*arrays))})
    (out/'proof.json').write_text(json.dumps(dict(archive=sha(file),sources={role:data['branches'][role]['contact_sha256'] for role in roles}),indent=2)+'\n')
assert sha(file)==json.loads((out/'proof.json').read_bytes())['archive']
with np.load(file) as z:
    assert z['roles'].tolist()==roles
    a,b,c=[z[k] for k in ('cached','fresh','points')]
with np.load(source/'conditions.npz') as z:
    assert z['arms'].tolist()==roles and z['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
    flags=z['flags'][:,-150:]
np.testing.assert_array_equal(a,(flags[...,None]&np.array([8,16]))==0)
assert a.shape==b.shape==c.shape==(6,150,896,2)
both=a.all(-1);fresh=b.all(-1);pose=(flags&3)==0
ok=both&pose;other=fresh&pose
rows=[];errors=[];focus=[];windows=[]
for i,role in enumerate(roles):
    e=ok[i].all(0);f=other[i].all(0)
    rows.append(dict(role=role,steps=ok[i].size,foot_disagreement=int((a[i]!=b[i]).any(-1).sum()),
        points_disagreement=int((b[i]!=(c[i]>0)).any(-1).sum()),gain_both=int((~both[i]&fresh[i]).sum()),
        lose_both=int((both[i]&~fresh[i]).sum()),gain_eligible=int((~ok[i]&other[i]).sum()),
        lose_eligible=int((ok[i]&~other[i]).sum()),old_windows=int(e.sum()),new_windows=int(f.sum()),
        gain_windows=int((~e&f).sum()),lose_windows=int((e&~f).sum())))
    for h in np.flatnonzero(e!=f):windows.append(dict(role=role,world=h,old=int(e[h]),fresh=int(f[h])))
changed=[]
for i,t,w in np.argwhere(ok!=other):
    changed.append(dict(role=roles[i],world=w,k=t+401,old=int(ok[i,t,w]),fresh=int(other[i,t,w]),
        old_left=int(a[i,t,w,0]),old_right=int(a[i,t,w,1]),new_left=int(b[i,t,w,0]),new_right=int(b[i,t,w,1]),
        points_left=c[i,t,w,0],points_right=c[i,t,w,1]))
save('changed.csv',changed)
events=read(imu/'events.csv')
for r in events:
    i=roles.index(r['role']);t=int(r['k'])-401;w=int(r['world'])
    assert int(r['truth'])==ok[i,t,w]
    errors.append(dict(**r,old_both=int(both[i,t,w]),fresh_both=int(fresh[i,t,w]),fresh_eligible=int(other[i,t,w]),
        left_points=c[i,t,w,0],right_points=c[i,t,w,1]))
for r in read(source/'motion.csv'):
    w=int(r['world']);k=int(r['k'])
    if (r['role'],w) not in [('floor-a',223),('floor-b',677)] or not 401<=k<=424:continue
    i=roles.index(r['role']);t=k-401
    assert [int(r[key]) for key in ('left','right')]==a[i,t,w].tolist()
    assert [int(r[key]) for key in ('left_fresh','right_fresh')]==b[i,t,w].tolist()
    focus.append(dict(role=r['role'],world=w,k=k,speed=r['speed_rad_s'],left=r['left'],right=r['right'],
        fresh_left=r['left_fresh'],fresh_right=r['right_fresh'],points_left=c[i,t,w,0],points_right=c[i,t,w,1],
        old=int(ok[i,t,w]),fresh=int(other[i,t,w])))
assert len(focus)==48
save('summary.csv',rows);save('events.csv',errors);save('focus.csv',focus)
if windows:save('windows.csv',windows)
print('Verified',flags.size,'observations and',6*896,'windows, changed',len(windows))
