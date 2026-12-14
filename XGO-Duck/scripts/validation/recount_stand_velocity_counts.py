"""Public verification: all worlds, masks and per-packet projection. Requires NumPy only."""
from pathlib import Path
import csv,json,sys,math,hashlib,zipfile,numpy as np
base=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parents[2]/'records/reports/stand-velocity-counts'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def npz(name):
    with np.load(out/name) as z:return dict(z)
decision=json.loads((out/'comparison.json').read_bytes())
s=npz('conditions.npz')
roles=s['arms'].tolist()
assert roles==['selected-first','selected-repeat','velocity-counts']
assert s['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
assert s['flags'].shape==(3,450,896) and s['roll'].shape==(3,896)
assert not decision['learning_updates'] and not decision['hardware_io']
worlds=read('worlds.csv');stats=read('postures.csv');focus=read('focus.csv')
assert len(worlds)==3*896 and len(stats)==24
fixed={152,176,223,297,404,428,439,677}
masks=[];labels=[];rates={}
for i,role in enumerate(roles):
    x=sorted((t for t in worlds if t['role']==role),key=lambda t:int(t['world']))
    assert [int(t['world']) for t in x]==list(range(896))
    assert {int(t['world']) for t in x if int(t['fixed'])}==fixed
    labels.append([(t['requested'],t['actual']) for t in x])
    good=s['flags'][i]==0
    cumulative=np.vstack((np.zeros(896,int),np.cumsum(good,0)))
    timely=(cumulative[150:]-cumulative[:-150]==150).any(0)
    terminal=good[-150:].all(0);roll=s['roll'][i].astype(bool)
    complete=timely&terminal&roll
    for t in focus:
        if t['role']==role:assert int(t['stable_controls'])==good[-150:,int(t['world'])].sum()
    for field,score in dict(timely=timely,terminal=terminal,roll=roll,complete=complete).items():
        np.testing.assert_array_equal([int(t[field]) for t in x],score)
        assert int(score.sum())==decision['arms'][i][field]
        for t in stats:
            if t['role']!=role:continue
            sub=[int(u['world']) for u in x if u[t['basis']]==t['pose']]
            assert len(sub)==int(t['total']) and score[sub].sum()==int(t[field])
            rates.setdefault((t['basis'],t['pose']),{})[role]=(int(t['timely']),len(sub))
    masks.append(set(np.flatnonzero(complete).tolist()))
    print(role,'timely terminal roll all',int(timely.sum()),int(terminal.sum()),int(roll.sum()),int(complete.sum()),'fixed missed',sorted(fixed-masks[-1]))
assert labels[0]==labels[1]==labels[2] and len(rates)==8
loss=[]
for key,group in rates.items():
    (a,n),(b,m),(c,p)=[group[role] for role in roles]
    assert n==m==p and n>0
    if c<max(a,b) or c/n<.95:loss.append(list(key))
assert sorted(loss)==sorted(decision['posture_losses'])
events=read('handoff.csv');detail=read('gate.csv')
assert len(events)==30
np.testing.assert_array_equal(s['flags'][0,:241],s['flags'][1,:241])
np.testing.assert_array_equal(s['flags'][0,:241],s['flags'][2,:241])
changed=set()
z=npz('blend.npz')
p=z['pack'];limits=z['limits']
assert p.shape==(len(detail),6,14)
assert z['names'][11]=='right_hip_pitch'
model=npz("inputs.npz")
unit=math.radians(50*360/4096)
assert abs(unit-decision['unit'])<1e-14
N=len(detail)
assert model["native"].shape[0]==N
for k,values in model.items():assert np.isfinite(values).all()
np.testing.assert_array_equal(model["native"][:,:6],z["inputs"][:,:6])
np.testing.assert_allclose(model['original']-model['shadow'],p[:,2]-model['output'],atol=3e-7,rtol=0)
np.testing.assert_allclose(p[:,2]-model['output'],np.broadcast_to(p[0,2]-model['output'][0],(N,14)),atol=3e-7,rtol=0)
for t in events:
    role=t['role'];cand=role==roles[-1];w=int(t['world'])
    lines=[(i,v) for i,v in enumerate(detail) if v['role']==role and int(v['world'])==w]
    if not t['entry']:
        assert not lines and not t['first_effect']
        continue
    assert len(lines)==25
    real=[];last=run=used=0
    for l,(i,v) in enumerate(lines):
        k=int(v['k']);x=(l+1)/25
        assert k==int(t['entry'])+l and int(v['offset'])==l and x==float(v['linear'])
        alpha=x
        assert alpha==float(v['alpha'])
        prev,path,stand,sent,received,plain=p[i]
        obs=z['inputs'][i]
        def project(a,stand):
            y=prev+np.clip(np.clip(path+a*(stand-path),*limits.T)-prev,-.04,.04)
            if not obs[8] and min(obs[6:8])>=.10:
                rate=(-obs[5]*obs[1]+obs[4]*obs[2])/max(1e-6,np.hypot(obs[4],obs[5]))
                extra=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0))
                target=np.clip(y[11]+extra,*limits[11])
                y[11]=prev[11]+np.clip(target-prev[11],-.04,.04)
            return y
        native=model['native'][i];used=model['used'][i]
        np.testing.assert_array_equal(native[34:48],model['output'][i-1] if l else np.zeros(14))
        np.testing.assert_array_equal(native[48:],0.)
        speed=native[20:34].astype(float)
        expected=(np.rint(speed/unit)*unit).astype(np.float32) if cand else speed
        np.testing.assert_array_equal(expected,used)
        err=float(abs(used-speed).max())
        assert abs(err-float(v['max_input_delta']))<1e-7 and err<=unit/2+1e-6
        np.testing.assert_allclose(project(alpha,stand),sent,rtol=0,atol=1e-6)
        np.testing.assert_allclose(project(alpha,model['original'][i]),plain,rtol=0,atol=1e-6)
        np.testing.assert_allclose(received,sent,rtol=0,atol=2e-5)
        assert abs(sent-prev).max()<.040001
        if not cand:np.testing.assert_array_equal(model['shadow'][i],model['output'][i])
        diff=abs(received.astype(float)-plain).max()
        assert abs(diff-float(v['delta']))<2e-7
        if diff>2e-5:real.append(k)
    assert (str(real[0]) if real else '')==t['first_effect']
    if real:
        assert cand
        changed.add(w)
shared=fixed-masks[0]-masks[1]
gains=shared&masks[2]&changed
assert sorted(changed)==decision['changed'] and sorted(gains)==decision['gains']
assert sorted(shared)==decision['shared_omissions'] and sorted((masks[0]&masks[1])-masks[2])==decision['lost']
passed=len(gains)>=2 and not loss and len(masks[2])>=max(map(len,masks[:2]))
assert passed==decision['pass_screen']
print('Recounted',s['flags'].size,'score samples and',len(events),'paths and',len(detail),'blend steps. Effects',sorted(changed),'gains',sorted(gains),'pass',passed)

def sha(x):return hashlib.sha256(x).hexdigest()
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
    api=policy();name=api.get_inputs()[0].name
    for key in ('shadow','output'):
        seq=model['native'].copy()
        if key=='output':seq[:,20:34]=model['used']
        predicted=np.vstack([api.run(None,{name:x[None]})[0] for x in seq])
        peak=abs(predicted-model[key]).max()
        print('ONNX',key,len(seq),'maximum error',float(peak))
        np.testing.assert_allclose(predicted,model[key],rtol=0,atol=2e-5)
