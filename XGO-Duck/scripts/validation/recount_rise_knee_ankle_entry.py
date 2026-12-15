"""Read the original six branches and compare first transfer commands. No learning or physics."""
import csv,io,sys,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-knee-ankle-entry'
src=out.parent/'rise-wait-floor'
cfg=json.loads((root/'configs/experiments/rise_knee_ankle_entry.json').read_bytes())
for name,digest in cfg['sources'].items():
    f=root/name
    raw=f.read_bytes() if f.suffix=='.npz' else f.read_text(encoding='utf8').encode('utf8')
    assert hashlib.sha256(raw).hexdigest()==digest,name
def rows(n):
    with (src/n).open(encoding='utf8') as f:return list(csv.DictReader(f))
def emit(n,data):
    buf=io.StringIO();wr=csv.DictWriter(buf,list(data[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(data)
    f=out/n
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
events=rows('decisions.csv')
dest={(x['role'],int(x['world'])):x for x in events}
loads={(x['role'],int(x['world']),int(x['k'])):x for x in rows('loads.csv')}
roles=['selected-first','selected-repeat','support-a','support-b','floor-a','floor-b']
worlds=sorted({k[1] for k in dest})
assert len(worlds)==8 and len(events)==len(dest)==48
joints=json.loads((out/'joints.json').read_bytes())
assert joints['indices']==list(range(7,21))
assert joints['names'][-3:]==['right_hip_pitch','right_knee','right_ankle']
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import window,motor,verified,read
    node=read(root/'project.json')['goal_execution']['rise_wait_floor']
    folder=verified(root/node['collection'],node['collection_sha256'])
    capture=read(folder);fields=[]
    for role in roles:
        b=capture['branches'][role]
        a=window(folder.parent/role,b,330,400)
        sent,_=motor(folder.parent/role,b)
        fields.append(dict(target=sent[230:301,worlds],rate=a['angular_velocity'][:,worlds],q=a['qpos'][:,worlds,7:]))
    np.savez_compressed(out/'excerpt.npz',worlds=worlds,roles=roles,**{k:np.stack([r[k] for r in fields]) for k in fields[0]})
with np.load(out/'excerpt.npz') as z:sample=dict(z)
assert list(sample['roles'])==roles and list(sample['worlds'])==worlds
with np.load(src/'before.npz') as z:
    for role in roles:
        for w in z['worlds']:
            m,n=roles.index(role),worlds.index(w)
            a,b=list(z['roles']).index(role),list(z['worlds']).index(w)
            np.testing.assert_array_equal(z['target'][a,155:,b],sample['target'][m,:,n])
            np.testing.assert_array_equal(z['rate'][a,154:,b],sample['rate'][m,:,n])
details=[];summary=[]
for (role,w),x in dest.items():
    m,n=roles.index(role),worlds.index(w)
    first=int(x['first']);entry=int(x['entry'])
    assert 331<=first-5<=entry<=389
    for k in range(first-5,entry+11):
        t=loads[role,w,k];assert t['eligible']==x['first'] and t['entry']==x['entry']
        u=sample['target'][m,k-330,n]-sample['target'][m,k-331,n]
        dq=sample['q'][m,k-329,n]-sample['q'][m,k-330,n]
        assert np.abs(u).max()<=.040002
        rec=dict(role=role,world=w,fixed=x['fixed'],complete=x['complete'],k=k,from_first=k-first,from_entry=k-entry,
                 head=int(t['head_contact']),left=float(t['left_bw']),right=float(t['right_bw']),
                 pitch=float(sample['rate'][m,k-330,n,1]),observed_tilt=float(t['observed_tilt']),
                 both=int(abs(u[12]-.04)<=.000002 and abs(u[13]+.04)<=.000002))
        for idx in (2,3,4,11,12,13):
            key=joints['names'][idx];rec[key]=float(u[idx]);rec[key+'_actual']=float(dq[idx])
        details.append(rec)
        if k==entry:
            nxt=loads[role,w,k+1]
            summary.append(dict(**rec,right_next=float(nxt['right_bw']),pitch_next=float(sample['rate'][m,k-329,n,1])))
emit('aligned.csv',details);emit('entry.csv',summary)
for role in roles:
    selected=[r for r in summary if r['role']==role and r['both']]
    print(role,[(r['world'],r['complete']) for r in selected])
print('Verified',len(details),'aligned records and',len(summary),'standing handoffs')
