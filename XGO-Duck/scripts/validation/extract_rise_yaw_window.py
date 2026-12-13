"""Extract matched, same-control state and delivered targets from the recorded simulation."""
from pathlib import Path
import numpy as np
import json,hashlib,csv
root=Path(__file__).resolve().parents[2]
cfg=json.loads((root/'configs/experiments/rise_yaw_window.json').read_bytes())
src=root/'records/evaluations/rise-early-integral'
out=src.with_name('rise-yaw-window')
out.mkdir(exist_ok=True)
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    return f
for path,h in cfg['source'].items():check(root/path,h)
meta=json.loads((src/'collection.json').read_bytes())
ids=cfg['worlds']
start,end=cfg['controls']
for role,branch in meta['branches'].items():
    chunks={key:[] for key in ['qpos','qvel','angular_velocity','original_feet','head_contact']}
    steps=[]
    for block in branch['chunks']:
        if block['last']<start or block['first']>end:continue
        with np.load(check(src/role/block['file'],block['sha256'])) as z:
            take=(z['control']>=start)&(z['control']<=end)
            steps.extend(z['control'][take])
            for key in chunks:chunks[key].append(z[key][take][:,ids])
    np.testing.assert_array_equal(steps,np.arange(start,end+1))
    packets={k:np.concatenate(v,0) for k,v in chunks.items()}
    with np.load(check(src/role/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
        packets['target']=z['actual_target'][start-100:end-99,ids]
        packets['actor']=z['actor_input'][start-100:end-99,ids]
    assert len(packets['target'])==len(steps)
    np.savez_compressed(out/(role+'.npz'),worlds=ids,k=steps,**packets)
    print(role,'max angular speed difference from base',abs(packets['angular_velocity']-packets['qvel'][:,:,3:6]).max())
