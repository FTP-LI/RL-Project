"""Match all cross-outcome pairs inside each scene. Anchor state precedes this step's command."""
from pathlib import Path
from itertools import product
import csv,io,json,sys,hashlib
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-after-transfer'
sources=['rise-support-delay','rise-knee-clock']
def read(p):return json.loads(p.read_bytes())
def table(f):return list(csv.DictReader(f.read_text(encoding='utf8').splitlines()))
def emit(name,seq):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(seq[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(seq)
    p=out/name
    if '--write' in sys.argv:p.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert p.read_text(encoding='utf8')==buf.getvalue(),p
proofs=[read(out.parent/src/'comparison.json') for src in sources]
assert all(proofs[0][k]==proofs[1][k] for k in ('physical','controller','memory'))
traces=[]
fields=[]
f=out/'signals.npz'
if '--export' in sys.argv:
    project=read(base/'project.json')
    from review_standing_transfer_repeatability import verified,motor,window
else:
    with np.load(f) as z:saved=dict(z)
for n,src in enumerate(sources):
    folder=out.parent/src
    if '--export' in sys.argv:
        node=project['goal_execution'][src.replace('-','_')]
        raw=verified(base/node['collection'],node['collection_sha256'])
        meta=read(raw)
    records=table(folder/'loads.csv')
    with np.load(folder/'conditions.npz') as z:flags=z['flags'];roles=z['arms'].tolist()
    for i,role in enumerate(roles):
        if '--export' in sys.argv:
            b=meta['branches'][role]
            a=window(raw.parent/role,b,330,420)
            target,_=motor(raw.parent/role,b)
        for world in (677,297,439):
            ev,=[r for r in table(folder/'outcomes.csv') if r['role']==role and int(r['world'])==world]
            idx=len(traces)
            entry=int(ev['entry'])
            k=np.arange(entry,entry+49)
            stable=int((flags[i,300:450,world]==0).sum())
            assert stable==int(ev['stable'])
            seq={int(r['k']):r for r in records if r['role']==role and int(r['world'])==world}
            loads=np.array([[float(seq[t][u]) for u in ['head_bw','left_bw','right_bw']] for t in k])
            if '--export' in sys.argv:
                data=dict(target=target[k-100,world],angle=a['qpos'][k-330,world,7:],angular=a['angular_velocity'][k-330,world])
            else:data={key:saved[key][idx] for key in saved}
            np.testing.assert_allclose(data['target'][:,1],[float(seq[t]['hip_target']) for t in k],rtol=0,atol=2e-6)
            np.testing.assert_allclose(data['angle'][:,1],[float(seq[t]['hip_position']) for t in k],rtol=0,atol=2e-6)
            np.testing.assert_allclose(np.linalg.norm(data['angular'],axis=-1),[float(seq[t]['body_speed']) for t in k],rtol=1e-6)
            fields.append(data)
            traces.append(dict(id=idx,source=src,role=role,world=world,entry=entry,stable=stable))
            data['load']=loads
            data['head']=np.array([int(seq[t]['head_contact']) for t in k])
if '--export' in sys.argv:np.savez_compressed(f,**{k:np.stack([d[k] for d in fields]) for k in ('target','angle','angular')})
assert len(traces)==18
emit('traces.csv',traces)
groups=dict(neck=[5],hip=[0,1,2,9,10,11],knee=[3,12],ankle=[4,13],head_joint=[6,7,8])
names=read(base/'records/experiments/rise-knee-clock/parameters.json')['walking']['joint_names']
def onset(mask,width):
    ii=np.flatnonzero(np.convolve(mask.astype(int),np.ones(width,int),'valid')==width)
    return int(ii[0]) if len(ii) else None
pairs=[];frames=[]
for x,y in product(traces,repeat=2):
    if x['world']!=y['world'] or x['stable']!=150 or y['stable']==150:continue
    a,b=fields[x['id']],fields[y['id']]
    delta={n:b[n].astype(float)-a[n] for n in b}
    va,vb=[np.linalg.norm(r['angular'].astype(float),axis=1) for r in (a,b)]
    signals=dict(speed=vb-va,left=delta['load'][:,1],right=delta['load'][:,2],head_flag=delta['head'])
    lim=dict(speed=.5,left=.1,right=.1,head_flag=1)
    for group,ix in groups.items():
        for channel in ('target','angle'):
            key=group+'_'+channel
            d=delta[channel][:,ix]
            signals[key]=d[np.arange(49),np.abs(d).argmax(1)]
            lim[key]=.04
    case=dict(world=x['world'],passed=x['id'],missed=y['id'],entry_gap=y['entry']-x['entry'])
    for length in [1,3]:
        row=dict(**case,width=length)
        for n,v in signals.items():
            t=onset(np.abs(v)>=lim[n],length)
            row[n]=t
            row[n+'_signed']=None if t is None else round(v[t],7)
            if n.endswith('_target') and t is not None:
                ix=groups[n[:-7]]
                row[n+'_joint']=names[ix[np.abs(delta['target'][t,ix]).argmax()]]
            elif n.endswith('_target'):row[n+'_joint']=''
        pairs.append(row)
    for t in range(49):
        frames.append(dict(**case,offset=t,good_k=x['entry']+t,miss_k=y['entry']+t,
          good_speed=va[t],miss_speed=vb[t],**{key:v[t] for key,v in signals.items()}))
emit('pairs.csv',pairs)
emit('frames.csv',frames)
for row in pairs:
    if abs(row['entry_gap'])<=4:
        print(*[row[k] for k in ['world','passed','missed','entry_gap','width','speed','left','right','neck_target','hip_target','knee_target','ankle_target','head_joint_target']])
print('Recounted',len(traces),'traces,',len(pairs)//2,'pairs and',len(frames),'paired observations')
