"""Pair the solver clock with handoff decisions; the nominal commands are same-input predictions."""
from pathlib import Path
import numpy as np,json,hashlib,csv,sys
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-spill'
cfg=json.loads((base/'configs/experiments/rise_pitch_spill.json').read_bytes())
src=out.parent/cfg['source']
def checked(p,h):
    data=p.read_bytes()
    assert hashlib.sha256(data.replace(b'\r\n',b'\n') if p.suffix=='.csv' else data).hexdigest()==h,p
    return p
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
for f,h in cfg['files'].items():checked(base/f,h)
with np.load(src/'handoff-traces.npz') as f:tr=dict(f)
with np.load(src/'blend.npz') as f:sensors=f['inputs'];pack=f['pack'].astype(float);limits=f['limits'];names=f['names'].tolist()
ids=tr['worlds'].tolist();roles=tr['roles'].tolist();focus=cfg['worlds']
assert names[2:5]==['left_hip_pitch','left_knee','left_ankle'] and names[13]=='right_ankle'
enter={(r['role'],int(r['world'])):int(r['entry']) for r in rows(src/'handoff.csv') if r['entry']}
gate=rows(src/'gate.csv')
ix={(r['role'],int(r['world']),int(r['k'])):i for i,r in enumerate(gate)}
N=cfg['steps']*5
dest=out/'substeps.npz'
if '--extract' in sys.argv:
    folder=base/'records/evaluations'/src.name
    ledger=json.loads(checked(folder/'collection.json',cfg['collection_sha256']).read_bytes())
    recordings=[]
    for a,role in enumerate(roles):
        with np.load(checked(folder/role/'substeps.npz',ledger['branches'][role]['substeps'])) as z:d=dict(z)
        assert d['ids'].tolist()==ids
        for j,w in enumerate(focus):
            h=ids.index(w);t=(enter[role,w]-342)*5
            sl=slice(t,t+N)
            np.testing.assert_array_equal(d['post_qvel'][sl,h],d['pre_qvel'][t+1:t+1+N,h])
            recordings.append(dict(v=d['pre_qvel'][sl,h],after=d['post_qvel'][sl,h],
                loads=d['post_bw'][sl,h,1:],command=d['target'][sl,h],
                torque=d['qfrc_actuator'][sl,h,6:]))
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in recordings]).reshape(3,4,N,-1) for k in recordings[0]})
with np.load(dest) as z:data=dict(z)
for a,role in enumerate(roles):
    for j,w in enumerate(focus):
        h=ids.index(w);start=enter[role,w]-342
        for key,original in [('v','v'),('command','u')]:
            np.testing.assert_array_equal(data[key][a,j,::5],tr[original][a,start:start+14,h])
        np.testing.assert_array_equal(data['after'][a,j,4::5],tr['v'][a,start+1:start+15,h])
        np.testing.assert_array_equal(data['after'][a,j,:-1],data['v'][a,j,1:])
        np.testing.assert_array_equal(data['command'][a,j],np.repeat(data['command'][a,j,::5],5,axis=0))
def save(name,items):
    f=out/name
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(items)
    old=rows(f)
    assert len(old)==len(items)
    for r,s in zip(items,old):
        for k,v in r.items():
            if isinstance(v,str):assert v==s[k]
            else:assert abs(float(s[k])-float(v))<1e-6
# Label contact forces by the time of the pose used for solving. Rates are read
# immediately before that solve. A command issued at 20 ms first changes rates at 24 ms.
signals={'knee_target':('command',3,'goal'),'left_target':('command',4,'goal'),'right_target':('command',13,'goal'),
         'knee_rate':('v',9,'rate'),'left_rate':('v',10,'rate'),'right_rate':('v',19,'rate'),
         'left_load':('loads',1,'load'),'right_load':('loads',2,'load'),'head_load':('loads',0,'load')}
components={k:data[t][...,i].astype(float) for k,(t,i,_) in signals.items()}
components['trunk_speed']=np.linalg.norm(data['v'][...,3:6].astype(float),axis=-1)
events=[];samples=[]
for j,w in enumerate(focus):
    for name,x in components.items():
        low,high,test=x[:,j];width=abs(high-low)
        distance=np.maximum(0,np.maximum(np.minimum(low,high)-test,test-np.maximum(low,high)))
        threshold=cfg['minima'][signals[name][-1] if name in signals else 'rate']
        idx=np.flatnonzero((distance>width)&(distance>=threshold))
        line=dict(world=w,signal=name,ms='',step='',a='',b='',candidate='',outside='',spread='')
        if len(idx):
            k=int(idx[0])
            line.update(ms=4*k,step=k//5,a=low[k],b=high[k],candidate=test[k],outside=distance[k],spread=width[k])
        events.append(line)
    for a,role in enumerate(roles):
        for k in range(N):
            samples.append(dict(world=w,role=role,ms=4*k,step=enter[role,w]+k//5,
                **{name:x[a,j,k] for name,x in components.items()}))
save('onset.csv',events);save('samples.csv',samples)
outputs=[];stats=[]
for w in ids:
    role=roles[2]
    if (role,w) not in enter:continue
    start=enter[role,w];hits=[];coupled=[]
    for t in range(1,25):
        pos=ix[role,w,start+t]
        prev,sent,motor,ref,plain,original,path,changed=pack[pos]
        np.testing.assert_array_equal(plain,path)
        alpha=(t+1)/25
        def apply(policy):
            cmd=prev+np.clip(np.clip(path+alpha*(policy-path),*limits.T)-prev,-.04,.04)
            sensor=sensors[pos]
            v=sensor[:6].astype(np.float32)
            if not sensor[8] and min(sensor[6:8])>=.10:
                rate=(-v[5]*v[1]+v[4]*v[2])/max(1e-6,np.hypot(v[4],v[5]))
                extra=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0))
                cmd[11]=prev[11]+np.clip(np.clip(cmd[11]+extra,*limits[11])-prev[11],-.04,.04)
            return cmd
        solo=original.copy();solo[2]=changed[2]
        np.testing.assert_allclose(apply(changed),motor,atol=2e-6,rtol=0)
        before=apply(original);after=apply(solo)
        np.testing.assert_allclose(before,ref,atol=2e-6,rtol=0)
        np.testing.assert_array_equal(np.delete(after,2),np.delete(before,2))
        assert abs(after[2]-motor[2])<2e-6
        delta=after[2]-before[2];other=np.delete(motor-ref,2)
        if abs(delta)>2e-5:hits.append(t)
        if abs(other).max()>2e-5:coupled.append(t)
        outputs.append(dict(world=w,offset=t,k=start+t,only_pitch=delta,knee=motor[3]-ref[3],
            left_ankle=motor[4]-ref[4],right_ankle=motor[13]-ref[13],other_max=abs(other).max()))
    stats.append(dict(world=w,first=hits[0] if hits else '',pitch=len(hits),other=len(coupled),
        only_other=len(set(coupled)-set(hits)),both=len(set(hits)&set(coupled))))
save('projected.csv',outputs);save('counts.csv',stats)
print('Verified',len(samples),'4ms samples,',len(events),'onsets and',len(outputs),'single-output projections')
