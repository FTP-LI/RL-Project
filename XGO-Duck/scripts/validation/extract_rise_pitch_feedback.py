"""One-input tests on the 25 decision packets from each delivered handoff. No environment stepping."""
from pathlib import Path
import numpy as np,csv,torch,json,hashlib
from getup_release_coverage import actor_model
from getup_value_bootstrap import td
from review_standing_transfer_repeatability import verified,read,motor,ROOT
out=ROOT/'records/reports/rise-pitch-feedback'
cfg=read(ROOT/'configs/experiments/rise_pitch_feedback.json')
src=ROOT/'records/evaluations'/cfg['source']
prior=out.parent/cfg['source']
plan=read(verified(ROOT/'configs/experiments/rise_head_free_streak.json',cfg['source_sha256']))
ledger=read(verified(src/'collection.json',cfg['collection_sha256']))
for f,h in cfg['files'].items():verified(ROOT/f,h)
torch.set_num_threads(1)
stand=np.asarray(plan['policy_home']['stand-and-base'],np.float32)
home=np.asarray(plan['environment']['model_home'],np.float32)
actor=actor_model(cfg['model'])
def act(x):return actor(td('actor',torch.from_numpy(x[None])))[0].detach().numpy().copy()
with (prior/'gate.csv').open() as f:gate=list(csv.DictReader(f))
with (prior/'timing.csv').open() as f:cases=[r for r in csv.DictReader(f) if r['entry']]
with np.load(prior/'blend.npz') as z:pack=z['pack'];names=z['names'].tolist()
assert names[cfg['joint']]=='left_hip_pitch' and len(cases)==24
index={(r['role'],int(r['world']),int(r['k'])):i for i,r in enumerate(gate)}
data=[]
with torch.inference_mode():
    for role,b in ledger['branches'].items():
        target,obs=motor(src/role,b)
        for r in cases:
            if role!=r['role']:continue
            w=int(r['world']);entry=int(r['entry'])
            history=np.zeros(14,np.float32)
            for t in range(cfg['length']):
                k=t+entry;i=index[role,w,k]
                x=obs[k-100,w].copy()
                prev,sent,_,_,_,_,path,policy=pack[i]
                np.testing.assert_allclose(target[k-101,w],prev,atol=2.e-5,rtol=0)
                np.testing.assert_allclose(target[k-100,w],sent,atol=2.e-5,rtol=0)
                x[6:20]+=home-stand
                x[34:48]=history;x[48:]=0.
                history=act(x)
                y=stand+history
                np.testing.assert_allclose(y,policy,atol=cfg['tolerance'],rtol=0)
                test=x.copy()
                # At entry there is no previous standing action. Preserve initialization.
                if t:test[36]=prev[2]-stand[2]
                y1=stand+act(test)
                data.append(dict(i=i,x=x,y=y,test=test,y1=y1))
np.savez_compressed(out/'replay.npz',stand=stand,**{k:np.stack([r[k] for r in data]) for k in data[0]})
print('Verified',len(data),'policy packets across all 14 outputs')
