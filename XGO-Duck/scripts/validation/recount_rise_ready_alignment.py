"""Audit two clocks and the complete hold mask for six archived rise groups."""
from pathlib import Path
import csv,io,json,sys,hashlib
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-ready-alignment'
src=out.parent/'rise-wait-floor'
cfg=json.loads((base/'configs/experiments/rise_ready_alignment.json').read_bytes())
def check(f,h):
    data=f.read_bytes()
    # Preserve the recorded hash across Git's LF and Windows CRLF checkouts.
    variants=[data]
    if f.suffix in ('.csv','.md'):
        lf=data.replace(b'\r\n',b'\n')
        variants.extend([lf,lf.replace(b'\n',b'\r\n')])
    assert any(hashlib.sha256(v).hexdigest()==h for v in variants),f
    return f
for f,h in cfg['sources'].items():check(base/f,h)
def read(name):
    with (src/name).open() as f:return list(csv.DictReader(f))
def emit(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
dec=read('decisions.csv')
log={(r['role'],int(r['world']),int(r['k'])):r for r in read('loads.csv')}
handoff={(r['role'],int(r['world'])):r for r in read('handoff.csv')}
flags=np.load(src/'conditions.npz')
roles=flags['arms'].tolist()
assert len(dec)==len(handoff)==48
f=out/'aligned.npz'
if '--export' in sys.argv:
    ledger=check(base/cfg['source'],cfg['sha256'])
    manifest=json.loads(ledger.read_bytes())
    assert not manifest['reserved_seed_used']
    allrows=[]
    for role in roles:
        world=[int(r['world']) for r in dec if r['role']==role]
        slot=manifest['branches'][role];folder=ledger.parent/role
        with np.load(check(folder/'pre-roll-standing.npz',slot['standing_sha256'])) as z:
            target=z['actual_target'][201:450,world]
        fields=['qpos','qvel','original_feet','active','angular_velocity','joint_envelope_ok']
        data={key:[] for key in fields}
        for chunk in slot['chunks']:
            if chunk['first']<301:continue
            with np.load(check(folder/chunk['file'],chunk['sha256'])) as z:
                assert z['control'][0]==chunk['first']
                for key in fields:data[key].append(z[key][:,world])
        allrows.append(dict(world=world,target=target,**{k:np.concatenate(v)[:250] for k,v in data.items()}))
    np.savez_compressed(f,**{key:np.stack([r[key] for r in allrows]) for key in allrows[0]})
z=dict(np.load(f))
history=np.load(out.parent/'rise-patch-pair/history.npz')
aligned=[];cases=[];miss=[]
for i,row in enumerate(dec):
    role=row['role'];world=int(row['world']);first=int(row['first']);entry=int(row['entry'])
    index=roles.index(role);h=z['world'][index].tolist().index(world)
    q,v,target,feet,active,omega,limits=[z[key][index,:,h] for key in ['qpos','qvel','target','original_feet','active','angular_velocity','joint_envelope_ok']]
    np.testing.assert_allclose(q[entry-301:entry-260,3:7],history['q'][i],atol=2e-6,rtol=0)
    tilt=np.degrees(np.arccos((1-2*(q[:,4:6].astype(float)**2).sum(1)).clip(-1,1)))
    speed=np.linalg.norm(omega,axis=-1)
    ok=[tilt<=15,speed<=1,abs(q[:,2]-.139158)<=.02,feet[:,0],feet[:,1],active,limits]
    mask=sum((~a.astype(bool)).astype(int)<<j for j,a in enumerate(ok))
    np.testing.assert_array_equal(mask,flags['flags'][index,200:450,world])
    stable=int((mask[100:]==0).sum())
    assert stable==int(row['stable'])
    key=dict(role=role,world=world)
    if 0<stable<150:
        for j in np.flatnonzero(mask[100:])+100:
            if stable<140 and j>105:continue
            tests=' '.join(v for n,v in enumerate(flags['conditions']) if mask[j]&(1<<n))
            live=log.get((role,world,j+301),{})
            miss.append(dict(**key,k=j+301,stable=stable,miss=tests,speed=speed[j],tilt=tilt[j],left=int(feet[j,0]),right=int(feet[j,1]),
                         left_bw=live.get('left_bw',''),right_bw=live.get('right_bw','')))
    x=handoff[role,world]
    recent=[log[role,world,k] for k in range(first-4,first+1)]
    support=min(float(u[field]) for u in recent for field in ('left_bw','right_bw'))
    outside=all(float(t['observed_tilt'])>15 for t in recent[-3:])
    assert abs(support-float(x['minimum']))<1e-6 and int(outside)==int(x['outside'])
    delay=(4 if support>=.4 else 3) if outside else 0
    detail={}
    for k in range(first-5,entry+31):
        j=k-301;rec=log[role,world,k]
        a,b,c,d=q[j,3:7].astype(float)/np.linalg.norm(q[j,3:7].astype(float))
        up=np.array([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)])
        speed_up=np.degrees(np.cross(up,v[j,3:6])[0]/np.sqrt(1-up[0]**2))
        item=dict(**key,k=k,ready_age=k-first,entry_age=k-entry,ready=int(rec['ready']),head=int(rec['head_contact']),
            elevation=np.degrees(np.arcsin(up[0])),rate=speed_up,yaw=up@v[j,3:6],
            left=float(rec['left_bw']),right=float(rec['right_bw']),speed=speed[j],stable=stable)
        for joint,n in [('hip',11),('knee',12),('ankle',13)]:
            item[joint+'_q']=q[j,n+7]
            item[joint+'_v']=v[j,n+6]
            item[joint+'_goal']=target[j,n]
            item[joint+'_error']=float(target[j,n])-q[j,n+7]
        aligned.append(item);detail[k]=item
    cases.append(dict(**key,first=first,entry=entry,wait=int(row['delay']),elapsed=entry-first,
        minimum=support,outside=int(outside),proposed_minimum=delay,stable=stable,
        knee0=detail[first]['knee_error'],v0=detail[first]['knee_v'],v1=detail[first+1]['knee_v'],
        right1=detail[first+1]['right'],rate2=detail[first+2]['rate'],angle0=detail[entry]['elevation'],
        angle10=detail[entry+10]['elevation'],angle30=detail[entry+30]['elevation']))
for key,rows in [('aligned',aligned),('summary',cases),('partial_holds',miss)]:emit(key,rows)
print('Reconciled',len(cases),'entries,',len(aligned),'aligned ticks, 7200 scored states.')
