"""Audit 4 ms actuation and support around the first post-handoff turn."""
from pathlib import Path
import numpy as np
import csv,json,hashlib,sys
out=Path(__file__).resolve().parents[2]/'records/reports/rise-hip-order'
raw=out.parents[1]/'evaluations'/out.name
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def table(name,rows):
    path=out/(name+'.csv')
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    with path.open() as f:
        for a,b in zip(rows,csv.DictReader(f),strict=True):
            assert a.keys()==b.keys()
            for k,x in a.items():
                if isinstance(x,str):assert x==b[k]
                else:assert abs(float(b[k])-x)<1e-6
packet=out/'order.npz'
if '--export' in sys.argv:
    m=read(raw/'results.json');pack={}
    for name,scene in m['scenes'].items():
        for suffix,field,prefix in [('.npz','sha256','ctl_'),('-solved.npz','solved','')]:
            file=raw/(name+suffix)
            assert sha(file)==scene[field]
            with np.load(file) as z:
                for key in z:pack.setdefault(prefix+key,[]).append(z[key])
    np.savez_compressed(packet,**pack);m['packet_hash']=sha(packet)
    (out/'receipt.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf8',newline='\n')
m=read(out/'receipt.json');assert sha(packet)==m['packet_hash']
assert m['elapsed_controls']==148 and m['physics_steps']==740 and not m['learning_updates'] and not m['hardware_io']
assert m['observed']==[297,167,223,465] and m['seed']==1257
assert list(m['scenes'])==['batch1','batch2','batch3','batch4']
assert all(x['proof']==m['snapshot']['proof'] for x in m['scenes'].values())
assert len({x['motion'] for x in m['scenes'].values()})==1
prior=out.parent/'rise-pitch-repeat'
meta=read(prior/'receipt.json')
assert m['snapshot']==meta['snapshot'] and m['worlds']==meta['worlds'] and sha(prior/'states.npz')==meta['packet_hash']
focus=[m['worlds'].index(w) for w in m['observed']]
with np.load(packet) as src:z=dict(src)
with np.load(prior/'states.npz') as old:
    for field in ['q','v','prev','loads','head','feet','obs','proposed','policy','target','received']:
        for i in range(4):np.testing.assert_array_equal(z['ctl_'+field][i,0],old[field][1,0])
assert np.argwhere(z['ctl_target']!=z['ctl_proposed']).tolist()==[[i,0,focus[0],2] for i in range(4)]
assert (abs(z['ctl_target']-z['ctl_prev'][:,:-1])<=.040002).all()
np.testing.assert_allclose(z['ctl_target'],z['ctl_received'],atol=2e-5,rtol=0)
np.testing.assert_allclose(z['ctl_prev'][:,1:],z['ctl_received'],atol=2e-5,rtol=0)
for key in ('q','v'):np.testing.assert_array_equal(z[key][:,::5],z['ctl_'+key][:,:-1,focus])
np.testing.assert_allclose(z['dt'],.004,atol=1e-10)
np.testing.assert_allclose(z['source'],z['ctl_received'][:,:,focus].repeat(5,axis=1),atol=1e-7,rtol=0)
np.testing.assert_allclose(z['delayed'][:,1:],z['source'][:,:-1],atol=1e-7,rtol=0)
np.testing.assert_allclose(z['delayed'][:,0],z['ctl_prev'][:,0,focus],atol=2e-5,rtol=0)
limit=m['layout']['step_limit'];prev=z['filtered'][:,:-1]
np.testing.assert_allclose(z['filtered'][:,1:],np.clip(z['delayed'][:,1:],prev-limit,prev+limit),atol=2e-6,rtol=0)
np.testing.assert_allclose(z['ctrl'][:,4::5],z['ctl_motor'][:,:,focus][...,m['layout']['motors']],atol=1e-6,rtol=0)
np.testing.assert_allclose(z['force'],z['torque'],atol=1e-6,rtol=0)
np.testing.assert_allclose(z['ctrl'],z['force'],atol=1e-6,rtol=0)
f=z['contacts'].astype(float)
assert np.isfinite(f).all()
np.testing.assert_array_equal((f[...,6]>0).sum(-1),z['count'])
rel=f[...,1:4]-z['com'][...,None,:]
mom=np.cross(rel,f[...,4:7])[...,2]+f[...,9]
M=[]
for group in [1,2,3]:
    active=f[...,0]==group
    np.testing.assert_allclose((f[...,6]*active).sum(-1),z['normal'][...,group],atol=3e-6)
    M.append((mom*active).sum(-1))
M=np.stack(M,axis=-1)
a,b,c,d=np.moveaxis(z['q'][...,3:7].astype(float),-1,0)
up=np.stack([2*(b*d-a*c),2*(c*d+a*b),a*a-b*b-c*c+d*d],axis=-1)/(a*a+b*b+c*c+d*d)[...,None]
yaw=(up*z['v'][...,3:6]).sum(-1)
tilt=np.degrees(np.arccos(up[...,2].clip(-1,1)))
assert m['layout']['names'][0]=='left_hip_yaw' and m['layout']['names'][10]=='right_hip_roll'
# k marks the state before the command. Each row carries the following 4 ms wrench.
worlds=m['observed'];zero=[]
for h in focus:
    offsets=z['ctl_offset'][:,:,h]
    times=np.arange(349,386)[None,:]-offsets
    valid=times[offsets>=0]
    assert valid.min()==valid.max()
    zero.append(int(valid[0]))
assert zero==[347,343,348,353]
fields=dict(tilt=tilt,yaw=yaw,Lbw=z['normal'][...,2]/z['weight'][:,None,None],
            Rbw=z['normal'][...,3]/z['weight'][:,None,None],Lmoment=M[...,1],Rmoment=M[...,2],head=M[...,0])
for name,h in [('Ly',0),('Rr',10)]:
    fields[name+'_pos']=z['q'][...,7+h]
    fields[name+'_vel']=z['v'][...,6+h]
    for key in ['source','delayed','torque','constraint']:
        fields[name+'_'+key]=z[key][...,h]
    fields[name+'_err']=fields[name+'_source']-fields[name+'_pos']
    fields[name+'_change']=fields[name+'_source']-z['ctl_prev'][:,:-1,focus,h].repeat(5,axis=1)
def stamp(t):return dict(k=349+t//5,sub=t%5,ms=4*(t-80))
samples=[];ranges=[]
for t in range(185):
    for i,w in enumerate(worlds):
        for j in range(4):
            samples.append(dict(batch=j+1,world=w,**stamp(t),from_entry_ms=4*t+(349-zero[i])*20,
                 **{k:x[j,t,i] for k,x in fields.items()}))
    for mode in ['step','entry']:
        indices=[t if mode=='step' else t+5*(v-zero[0]) for v in zero]
        if min(indices)<0 or max(indices)>=185 or 349*5+t<max(zero)*5 and mode=='step':continue
        row=dict(clock=mode,**stamp(t),from_entry_ms=t*4+40)
        for name,x in fields.items():
            case=x[:,t,0];peers=np.concatenate([x[:,indices[i],i] for i in [1,2,3]])
            for k,group in [('focus',case),('peer',peers)]:
                row[name+'_'+k+'_lo']=group.min();row[name+'_'+k+'_hi']=group.max()
        ranges.append(row)
table('signals',samples);table('ranges',ranges)
events=[]
for j in range(4):
    def f(key):return fields[key][j,:,0]
    def find(flag,lo,hi,length=1):
        return next((4*(u-80) for u in range((lo-349)*5,(hi-349)*5) if flag[u:u+length].all()),9999)
    def at(key,u):return f(key)[80+u//4]
    # Track the final approach to zero, not the earlier left-hip reversal near k357.
    events.append(dict(batch=j+1,
        Rr_first_increase=find(f('Rr_change')>2e-5,355,365),
        Ly_first_increase=find(f('Ly_change')>2e-5,358,365),
        Rr_torque_positive=find(f('Rr_torque')>0,361,365),
        Ly_torque_positive=find(f('Ly_torque')>0,361,365),
        Rr_above_03=find(f('Rr_vel')>.30,361,365,3),
        Ly_below_001=find(abs(f('Ly_vel'))<.01,361,367,3),
        turn_positive=find(f('yaw')>0,361,369,3),
        left_zero=find(f('Lbw')==0,365,372),
        left_zero_8ms=find(f('Lbw')==0,365,372,2),
        Ly365=at('Ly_vel',0),Rr365=at('Rr_vel',0),yaw365=at('yaw',0),
        left_365_369=4*f('Lmoment')[80:100].sum(),right_365_369=4*f('Rmoment')[80:100].sum(),
        yaw369=at('yaw',80)))
table('events',events)
print('Verified',len(samples),'world-steps,',len(ranges),'clock rows and',len(events),'onset records')
