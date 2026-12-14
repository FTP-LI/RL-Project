"""Replay the PC package. Use recorded observations only; never load board drivers."""
from pathlib import Path
import numpy as np,hashlib,zipfile,json,sys
import onnxruntime as ort
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-package-blend'
spec=json.loads((base/'configs/experiments/stand_package_blend.json').read_bytes())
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
import csv
with np.load(out/'samples.npz') as z:d=dict(z)
limits=d['limits'];stand=d['stand'];home=d['home']
cmd=np.zeros_like(d['cmd']);network=np.zeros_like(cmd)
accum=np.zeros_like(cmd);shift=np.zeros_like(cmd);offsets=np.zeros_like(cmd)
for i,case in enumerate(d['sensed']):
    previous=d['previous'][i,0].copy()
    history=np.zeros(14,np.float32)
    for t,sensed in enumerate(case):
        x=sensed.copy();x[6:20]+=home-stand;x[34:48]=history;x[48:]=0.
        history=session.run(None,{key:x[None]})[0].reshape(14)
        network[i,t]=history
        def deliver(v):return previous+np.clip(np.clip(v,*limits.T)-previous,-.04,.04)
        # Rebuild the rise side from the exported components. No previous command readback after tick 0.
        goal=d['plan'][i,t]+d['integral'][i,t]-d['brake'][i,t]
        rise=deliver(goal)
        alpha=(t+1)/25.
        mixed=rise+alpha*(stand+history-rise)
        target=deliver(mixed)
        accum[i,t]=rise
        shift[i,t]=mixed
        if not d['head'][i,t] and min(d['feet'][i,t])>=.10:
            rate=(-x[5]*x[1]+x[4]*x[2])/max(1e-6,np.hypot(x[4],x[5]))
            damping=-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0.))
            dest=np.clip(target[11]+damping,*limits[11])
            old=target[11]
            target[11]=previous[11]+np.clip(dest-previous[11],-.04,.04)
            offsets[i,t,11]=target[11]-old
        cmd[i,t]=target
        previous=target
result=out/'replay.npz'
if '--write' in sys.argv:
    np.savez_compressed(result,network=network,rise=accum,mixed=shift,cmd=cmd,feedback=offsets)
with np.load(result) as z:
    for field,ref in [('network',network),('rise',accum),('mixed',shift),('cmd',cmd),('feedback',offsets)]:
        np.testing.assert_allclose(z[field],ref,rtol=0,atol=2e-5)
for name,a,b in [('network',network,d['output']),('target',cmd,d['cmd'])]:
    error=abs(a-b)
    print(name,'24 blend steps',error[:,:24].size,error[:,:24].max(),'full',error[:,24].size,error[:,24].max(),'above tolerance',int((error>2e-5).sum()))
