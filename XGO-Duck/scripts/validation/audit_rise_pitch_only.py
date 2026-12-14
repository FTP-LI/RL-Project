"""Audit every history packet and its projection. --extract needs local simulator logs.
--infer reruns the frozen actor on the published 61-component input arrays."""
from pathlib import Path
import hashlib,csv,json,sys
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-pitch-only'
model=json.loads((root/'configs/experiments/rise_pitch_feedback.json').read_bytes())['model']
def rows(f):
    with (out/f).open() as h:return list(csv.DictReader(h))
with np.load(out/'blend.npz') as z:p=z['pack'];limits=z['limits'];sensor=z['inputs']
details=rows('gate.csv')
cases=rows('timing.csv')
indices={(r['role'],int(r['world']),int(r['k'])):i for i,r in enumerate(details)}
dest=out/'feedback.npz'
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import motor,verified,read
    node=read(root/'project.json')['goal_execution']['rise_pitch_only']
    c=read(verified(root/node['collection'],node['collection_sha256']))
    cfg=read(verified(root/node['protocol'],node['protocol_sha256']))
    assert cfg['models']['stand-and-base']==model
    stand=np.asarray(cfg['policy_home']['stand-and-base'],np.float32)
    home=np.asarray(cfg['environment']['model_home'],np.float32)
    data=[]
    for role,b in c['branches'].items():
        folder=root/cfg['record']/role
        target,obs=motor(folder,b)
        records=read(verified(folder/'pivot-journal/confirmation.json',b['confirmation.json']))
        for r in cases:
            if role!=r['role'] or not r['entry']:continue
            w=int(r['world']);entry=int(r['entry'])
            for t in range(25):
                k=entry+t;idx=indices[role,w,k]
                x=obs[k-100,w].copy()
                x[6:20]+=home-stand;x[48:]=0.
                if t:
                    saved=np.array(records[str(w)][k-342]['packet'],np.float32)
                    x[34:48]=saved[34:48]
                    np.testing.assert_array_equal(x,saved)
                else:x[34:48]=0.
                data.append((idx,x))
    np.savez_compressed(dest,index=[i for i,x in data],packets=[x for i,x in data],stand=stand)
with np.load(dest) as z:index=z['index'];packets=z['packets'];stand=z['stand']
assert len(index)==len(set(index))==25*sum(bool(r['entry']) for r in cases)
assert len(index)>0 and packets.shape==(len(index),61)
np.testing.assert_allclose(packets[:,:6],sensor[index,:6],rtol=0,atol=1e-6)
actual=packets.copy()
n=0;active=0
for r in cases:
    if not r['entry']:continue
    for t in range(25):
        k=int(r['entry'])+t;idx=indices[r['role'],int(r['world']),k]
        assert index[n]==idx
        if t:
            np.testing.assert_allclose(packets[n,34:48]+stand,p[idx-1,7],atol=1e-6,rtol=0)
            if r['role']=='pitch-only':
                actual[n,36]=p[idx,0,2]-stand[2];active+=1
        else:np.testing.assert_array_equal(packets[n,34:48],0.)
        n+=1
ind=np.flatnonzero(np.arange(n)%25!=0)
outputs=p[index,7]
before=outputs.copy();before[ind]=p[index[ind],5]
changed=np.nonzero(actual!=packets)
assert set(changed[1])=={36} and len(changed[0])<=active
np.testing.assert_array_equal(outputs[np.arange(n)%25==0],before[np.arange(n)%25==0])
np.testing.assert_array_equal(np.delete(outputs,2,axis=1),np.delete(before,2,axis=1))
if '--infer' in sys.argv:
    from getup_release_coverage import actor_model
    from getup_value_bootstrap import td
    import torch
    torch.set_num_threads(1)
    actor=actor_model(model)
    with torch.inference_mode():
        for arr,expect in [(packets,before),(actual,outputs)]:
            calc=np.stack([stand+actor(td('actor',torch.from_numpy(x[None])))[0].detach().numpy() for x in arr])
            if arr is actual:calc[:,np.arange(14)!=2]=before[:,np.arange(14)!=2]
            np.testing.assert_allclose(calc,expect,atol=2e-5,rtol=0)
    print('Replayed',2*n,'actor calls with pitch selection at tolerance 2e-5 rad')
print('Checked',n,'standing packets,',active,'feedback slots,',len(changed[0]),'changes restricted to index 36')
