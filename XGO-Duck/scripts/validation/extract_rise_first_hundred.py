"""Recover the original planning inputs from verified disk snapshots; no physics integration."""
from pathlib import Path
import numpy as np, hashlib, json, torch, mujoco
from getup_forward_support_feedback import ForwardSupportFeedback
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-first-hundred'
src=out.parent/'rise-knee-feedback'
def checked(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
    return f
def read(p):return json.loads(p.read_bytes())
cfg=read(root/'configs/experiments/rise_first_hundred.json')
spec=read(checked(root/'configs/experiments/rise_knee_feedback.json',cfg['prior']))
meta=read(checked(src/'receipt.json',cfg['source']))
file=root/'records/evaluations/rise-wait-floor/selected-first/pivot-journal/native-planner.mjb'
m=mujoco.MjModel.from_binary_path(str(checked(file,spec['model_hash'])))
addr=np.array([m.jnt_qposadr[m.joint('robot/'+k).id] for k in cfg['names']])
np.testing.assert_array_equal(addr,np.arange(7,21))
parts={}
for tag,s in meta['snapshots'].items():
    path=Path.home()/'XGO-Duck/rise-load-timing'/spec['parent_attempt']/(s['stem']+'.pt')
    saved=torch.load(checked(path,s['memory_sha256']),map_location='cpu',weights_only=False)
    b=saved['robots'][int(tag)]
    assert b['entry'] is None and not b['gap'] and np.all(b['history']==0)
    assert s['clock']+b['advance']>=400
    with np.load(checked(src/(tag+'.npz'),meta['traces'][tag])) as z:
        n=s['clock'];traj=b['path'];entries=[meta['arms'][tag+'-'+name]['entry'] for name in meta['order']]
        T=max(entries)+5-n
        frames=np.arange(T)+n+b['advance']
        parts[tag+'_path']=traj[np.minimum(frames-175,len(traj)-1)]
        parts[tag+'_initial']=b['integral']
        parts[tag+'_clock']=frames
        offsets=np.zeros((4,T,14),np.float32)
        for j in range(4):
            law=ForwardSupportFeedback(m,addr,cfg['names'])
            law.reference=b['reference'].copy()
            for i,k in enumerate(frames):
                data=law.measure(0,int(k),z['q'][j,i],z['v'][j,i],z['loads'][j,i,1:])
                offsets[j,i,law.indices]=np.array(data['offset_rad'],np.float32)
        parts[tag+'_brake']=offsets
        print(tag,n,frames[0],entries,T,b['reference'],flush=True)
np.savez_compressed(out/'planner.npz',**parts)
