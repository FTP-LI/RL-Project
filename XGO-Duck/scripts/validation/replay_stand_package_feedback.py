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
history={}
for mode in ['recorded','recursive','sent']:
    y=np.empty_like(d['raw'])
    for i,case in enumerate(d['x']):
        h=np.zeros(14,np.float32)
        for t,row in enumerate(case):
            if t and mode=='recorded':h=d['raw'][i,t-1].copy()
            if t and mode=='sent':h=d['prev'][i,t]-d['home']
            if d['knees'][i,t]:h[[3,12]]=(d['prev'][i,t]-d['home'])[[3,12]]
            x=row.copy();x[34:48]=h
            h=session.run(None,{key:x[None]})[0].reshape(14)
            y[i,t]=h
    history[mode]=y
    print(mode,abs(y-d['raw']).max(),abs(y-d['raw']).mean())
assert np.isfinite(np.stack(list(history.values()))).all()
f=out/'outputs.npz'
if '--write' in sys.argv:np.savez_compressed(f,**history)
with np.load(f) as z:
    for k,y in history.items():np.testing.assert_allclose(y,z[k],atol=2e-5,rtol=0)
print('Verified packaged model',sha(model),ort.__version__)
