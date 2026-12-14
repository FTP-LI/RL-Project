"""Replay the PC package. Use recorded observations only; never load board drivers."""
from pathlib import Path
import numpy as np,hashlib,zipfile,json,sys
import onnxruntime as ort
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-package-feedback'
spec=json.loads((base/'configs/experiments/stand_package_feedback.json').read_bytes())
index=(out.parent/'offline-slot-rehearsal/packages.json').read_bytes()
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(index.replace(b"\r\n",b"\n"))==spec['package_index']
meta=next(p for p in json.loads(index)['packages'] if p['name']=='pc-low-friction-2247.zip')
package=base/'artifacts/packages/project'/meta['name']
assert sha(package.read_bytes())==meta['sha256']
name='models/stand-and-base.onnx'
with zipfile.ZipFile(package) as z:model=z.read(name)
assert sha(model)==meta['entries'][name]
options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
session=ort.InferenceSession(model,sess_options=options,providers=['CPUExecutionProvider'])
key=session.get_inputs()[0].name
with np.load(out/'samples.npz') as z:d=dict(z)

# Replay the standing phase using prior local targets for all feedback after the blend.
# The full simulator is not run: gravity, angular velocity and support remain recorded inputs.
with (out.parent/'rise-entry-wait/loads.csv').open() as stream:
    import csv
    loads={(r['role'],int(r['world']),int(r['k'])):r for r in csv.DictReader(stream)}
limits=d['limits']
home=d['home'];knees=[3,12];i_hip=11
cmd=np.zeros_like(d['cmd'])
actions=np.zeros_like(d['raw'])
resets=np.zeros_like(d['knees'])
for i,case in enumerate(d['x']):
    previous=d['prev'][i,24].copy()
    history=np.zeros(14,np.float32)
    gaps=[]
    for t,sensed in enumerate(case):
        x=sensed.copy()
        swap=len(gaps)==3 and bool((np.diff(gaps,axis=0)>.04).all(axis=0).any())
        if swap:history[knees]=previous[knees]-home[knees]
        resets[i,t]=swap
        x[34:48]=history
        history=session.run(None,{key:x[None]})[0].reshape(14)
        actions[i,t]=history
        if t<24:continue
        target=previous+np.clip(np.clip(home+history,*limits.T)-previous,-.04,.04)
        s=loads[d['role'][i],d['world'][i],d['entry'][i]+t]
        if int(s['head_contact'])==0 and min(float(s['left_bw']),float(s['right_bw']))>=.10:
            rate=(-x[5]*x[1]+x[4]*x[2])/max(1e-6,np.hypot(x[4],x[5]))
            damping=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0.))
            dest=np.clip(target[i_hip]+damping,*limits[i_hip])
            target[i_hip]=previous[i_hip]+np.clip(dest-previous[i_hip],-.04,.04)
        cmd[i,t]=target
        gaps.append(abs((home+history-target)[knees]))
        del gaps[:-3]
        previous=target
f=out/'controller.npz'
if '--write' in sys.argv:np.savez_compressed(f,actions=actions,cmd=cmd[:,24:],resets=resets)
with np.load(f) as z:
    np.testing.assert_allclose(cmd[:,24:],z['cmd'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(actions,z['actions'],atol=2e-5,rtol=0)
    np.testing.assert_array_equal(resets,z['resets'])
delta=abs(cmd[:,24:]-d['cmd'][:,24:])
print('Reconstructed',int(resets.sum()),'knee history resets. Mismatched:',int((resets!=d['knees']).sum()))
print('Target MAE, max, above tolerance:',delta.mean(),delta.max(),(delta>2e-5).sum())
