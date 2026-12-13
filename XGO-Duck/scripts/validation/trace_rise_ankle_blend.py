"""Reconstruct ankle targets and rigorous pre-blend bounds. Offline inference only."""
import numpy as np
import torch
from review_standing_transfer_repeatability import verified,read,motor,table,ROOT,window
from getup_release_coverage import actor_model
from getup_value_bootstrap import td

out=ROOT/'records/reports/rise-ankle-blend'
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    spec=read(ROOT/'configs/experiments/rise_ankle_blend.json')
    for name,h in spec['source'].items():verified(ROOT/name,h)
    cfg=read(ROOT/'configs/experiments/rise_early_integral.json')
    folder=ROOT/cfg['record']
    c=read(folder/'collection.json')
    model=cfg['models']['stand-and-base']
    verified(ROOT/model['model'],model['model_sha256'])
    actor=actor_model(model)
    names=cfg['walking']['joint_names']
    joint=names.index(spec['joint'])
    knees=[names.index(n+'_knee') for n in ('left','right')]
    stand=np.asarray(cfg['policy_home']['stand-and-base'],np.float32)
    home=np.asarray(cfg['environment']['model_home'],np.float32)
    limits=np.asarray(cfg['environment']['joint_limits'],np.float32)
    n=cfg['upright_transfer']['blend_controls']
    assert n==25 and joint==13
    step=spec['limit']
    eps=spec['eps']
    rows=[]
    for role,b in c['branches'].items():
        f=folder/role
        events=read(verified(f/'pivot-journal/dwell-events.json',b['dwell-events.json']))
        target,obs=motor(f,b)
        a=window(f,b,301,500)
        for label,ev in events.items():
            entry=next((x['control'] for x in ev if x['entry']),None)
            if entry is None:continue
            w=int(label)
            h=np.zeros(14,np.float32)
            swaps={x['control'] for x in ev if x['knees']}
            for t in range(61):
                k=entry+t
                prev=target[k-101,w]
                actual=target[k-100,w]
                x=obs[k-100,w].copy()
                x[6:20]+=home-stand
                if k in swaps:h[knees]=prev[knees]-stand[knees]
                x[34:48]=h
                x[48:]=0.
                h=actor(td('actor',torch.from_numpy(x[None])))[0].detach().numpy().copy()
                raw=stand+h
                def issue(y):
                    return prev+np.clip(np.clip(y,*limits.T)-prev,-step,step)
                alpha=min(1.,(t+1)/n)
                low=issue(limits[:,0]);high=issue(limits[:,1])
                lo=issue(low+alpha*(raw-low))[joint]
                hi=issue(high+alpha*(raw-high))[joint]
                fixed=issue(raw)[joint]
                now=actual[joint]
                assert lo-eps<=now<=hi+eps,(role,w,k,lo,hi,now)
                if t>=24:
                    np.testing.assert_allclose(issue(raw)[knees+[joint]],actual[knees+[joint]],atol=eps,rtol=0)
                rows.append(dict(role=role,world=w,k=k,offset=t,entry=entry,weight=alpha,
                    raw=raw[joint],previous=prev[joint],stand_only=fixed,low=lo,high=hi,
                    target=now,angle=a['qpos'][k-301,w,7+joint],speed=a['qvel'][k-301,w,6+joint],
                    mixed_difference=int(abs(now-fixed)>eps),at_rate=int(abs(abs(now-prev[joint])-step)<eps),
                    at_joint=int(min(abs(limits[joint]-now))<eps),knee_swap=int(k in swaps)))
    assert len(rows)==1464
    table(out/'ankle.csv',rows)
    print('Verified intervals',len(rows),'full',sum(r['weight']==1 for r in rows),'mixed differences',sum(r['mixed_difference'] for r in rows))
if __name__=='__main__':main()
