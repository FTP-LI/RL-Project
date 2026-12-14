"""In-memory feedback fixtures and recursive standing policy evaluation. No live transport."""
from pathlib import Path
import numpy as np,hashlib,zipfile,json,sys,csv,math,struct
from decode_stand_state_packet import decode,velocities
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-packet-replay'
src=out.parent/'stand-package-rise'
cfg=json.loads((base/'configs/experiments/stand_packet_replay.json').read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
for file,h in cfg['inputs'].items():
    b=(base/file).read_bytes()
    assert sha(b if file.endswith('.npz') else b.replace(b'\r\n',b'\n'))==h,file
def npz(f):
    with np.load(f) as z:return dict(z)
d=npz(src/'samples.npz')
stream=npz(src/'observations.npz')
control=npz(src/'replay.npz')
names=cfg['velocity_sources']
source=json.loads((out.parent/'board-support-audit/source-map.json').read_bytes())
unit=math.radians(json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())['SERVO_SPEED_UNIT']*360/4096)
def packet(seq,period,a):
    # Only the velocity slots are varied. IMU, angle and target slots in this fixture are unused.
    v=dict(zip(source['policy_ids'],np.degrees(a)))
    fields=[v.get(n,0.) for n in source['motor_ids']]
    tick=seq*period
    row=decode(struct.pack(source['wire_format'],b'DQS1',1,1,32767,seq,tick,tick,seq,0,period,0,0,0,0,
        *(6*[0]),*(15*[0.]),*fields,*(15*[0.])))
    return row.velocities
def trace(s,mode):
    if mode=='policy':return stream['sensed'][s,:,20:34].copy()
    v=stream['v'][s,:,6:].astype(float)
    dt=10000 if '10' in mode else 20000
    if dt==10000:
        values=np.empty((2*len(v)-1,14))
        values[::2]=v
        values[1::2]=v[:-1] if mode=='ema10_hold' else .5*(v[1:]+v[:-1])
    else:values=v
    if mode!='truth':values=np.rint(values/unit)*unit
    history=None;result=[]
    for z,a in enumerate(values):
        speed=packet(z,dt,a)
        history=velocities(history,speed,dt/1e6) if mode.startswith('ema') else speed
        result.append(history)
    j=np.arange(131)*(20000//dt)-int(mode=='ema10_late')
    return np.array(result,dtype=np.float32)[np.maximum(0,j)]
pairs=list(zip(stream['role'],stream['world']))
inputs=np.empty((len(names),16,25,14),np.float32)
for i,(role,w,k) in enumerate(zip(d['role'],d['world'],d['entry'])):
    s=pairs.index((role,w));t=int(k)-300
    assert t>0 and stream['entry'][s]==k
    np.testing.assert_array_equal(stream['sensed'][s,t:t+25],d['sensed'][i])
    for j,name in enumerate(names):
        inputs[j,i]=trace(s,name)[t:t+25]
def policy():
    import onnxruntime as ort
    spec=json.loads((base/'configs/experiments/stand_package_rise.json').read_bytes())
    index=(out.parent/'offline-slot-rehearsal/packages.json').read_bytes()
    assert sha(index.replace(b"\r\n",b"\n"))==spec['package_index']
    meta=next(p for p in json.loads(index)['packages'] if p['name']=='pc-low-friction-2247.zip')
    package=base/'artifacts/packages/project'/meta['name']
    assert sha(package.read_bytes())==meta['sha256']
    name='models/stand-and-base.onnx'
    with zipfile.ZipFile(package) as z:model=z.read(name)
    assert sha(model)==meta['entries'][name]
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    return ort.InferenceSession(model,sess_options=options,providers=['CPUExecutionProvider'])
if '--model' in sys.argv:
    session=policy();key=session.get_inputs()[0].name
    network=np.empty((2,*inputs.shape),np.float32)
    for mode in range(2):
        for j,variant in enumerate(names):
            for i in range(16):
                previous=np.zeros(14,np.float32)
                for t in range(25):
                    x=d['sensed'][i,t].copy()
                    x[6:20]+=d['home']-d['stand']
                    x[20:34]=inputs[j,i,t]
                    # In isolated mode, always start a step from the unquantized reference policy history.
                    x[34:48]=control['network'][i,t-1] if mode==0 and t else previous
                    x[48:]=0.
                    previous=session.run(None,{key:x[None]})[0].reshape(14)
                    network[mode,j,i,t]=previous
    if '--write' in sys.argv:np.savez_compressed(out/'policy.npz',network=network,velocities=inputs)
record=npz(out/'policy.npz')
np.testing.assert_allclose(record['velocities'],inputs,atol=1e-6,rtol=0)
if '--model' in sys.argv:np.testing.assert_allclose(network,record['network'],atol=2e-5,rtol=0)
network=record['network']
assert network.shape==(2,7,16,25,14) and np.isfinite(network).all()
def deliver(v,prev):
    return prev+np.clip(np.clip(v,*d['limits'].T)-prev,-.04,.04)
cmd=np.empty_like(network)
for mode in range(2):
    for j,name in enumerate(names):
        previous=d['previous'][:,0].copy()
        for t in range(25):
            if mode==0 and t:previous=control['cmd'][:,t-1]
            rise=deliver(d['plan'][:,t]+d['integral'][:,t]-d['brake'][:,t],previous)
            raw=rise+((t+1)/25.)*(d['stand']+network[mode,j,:,t]-rise)
            target=deliver(raw,previous)
            for i in range(16):
                if d['head'][i,t] or min(d['feet'][i,t])<.10:continue
                x=d['sensed'][i,t]
                rate=(-x[5]*x[1]+x[4]*x[2])/max(1e-6,np.hypot(x[4],x[5]))
                delta=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0.))
                dest=np.clip(target[i,11]+delta,*d['limits'][11])
                target[i,11]=previous[i,11]+np.clip(dest-previous[i,11],-.04,.04)
            assert abs(target-previous).max()<=.040001
            assert np.all((target>=d['limits'][:,0]-1e-6)&(target<=d['limits'][:,1]+1e-6))
            cmd[mode,j,:,t]=target
            previous=target
    np.testing.assert_allclose(cmd[mode,0],d['cmd'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(network[mode,0],control['network'],atol=2e-5,rtol=0)
np.testing.assert_allclose(cmd[0,:,:,0],cmd[1,:,:,0],atol=1e-6,rtol=0)
stats=[];paths=[]
for mode,label in enumerate(['isolated','recursive']):
    for j,name in enumerate(names):
        ref=0 if j<2 else 1 if j==2 else 2 if j==3 else 3 if j==4 else 4
        z=cmd[mode,j]
        for base_id in sorted(set([ref,1])):
            error=abs(z.astype(float)-cmd[mode,base_id])
            hit=error>2e-5
            keys=dict(mode=label,source=name,reference=names[base_id])
            stats.append(dict(**keys,total=error.size,changed=int(hit.sum()),paths=int(hit.any(axis=(1,2)).sum()),
                mae=round(float(error.mean()),7),max_error=round(float(error.max()),7)))
            for i in range(16):
                k,n=np.unravel_index(np.argmax(error[i]),error[i].shape)
                paths.append(dict(**keys,role=d['role'][i],world=d['world'][i],entry=d['entry'][i],
                    changed=int(hit[i].sum()),peak_k=int(d['entry'][i]+k),joint=int(n),max_error=round(float(error[i,k,n]),7)))
for file,items in [('summary.csv',stats),('paths.csv',paths)]:
    f=out/file
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n');wr.writeheader();wr.writerows(items)
    with f.open() as h:
        copied=list(csv.DictReader(h))
    assert len(copied)==len(items)
    for old,row in zip(copied,items):
        for k,val in row.items():
            if k in ('mae','max_error'):assert abs(float(old[k])-val)<1e-6
            else:assert old[k]==str(val)
print('Verified',cmd.size,'commands including both histories. Baseline max error',abs(cmd[1,0]-d['cmd']).max())
