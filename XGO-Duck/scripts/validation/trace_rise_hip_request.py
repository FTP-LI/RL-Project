"""Replay the standing policy with archived inputs. Never infer a load from a contact flag."""
import numpy as np
import torch
from review_standing_transfer_repeatability import verified,read,motor,table,ROOT
from getup_release_coverage import actor_model
from getup_value_bootstrap import td
out=ROOT/'records/reports/rise-hip-request'
spec=read(ROOT/'configs/experiments/rise_hip_request.json')
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    for f,h in spec['source'].items():verified(ROOT/f,h)
    cases=spec['cases']
    with np.load(out.parent/'rise-late-rebound/aligned.npz') as f:a=dict(f)
    cfg=read(ROOT/'configs/experiments/rise_entry_tilt.json')
    model=cfg['models']['stand-and-base']
    actor=actor_model(model)
    stand=np.asarray(cfg['policy_home']['stand-and-base'],np.float32)
    home=np.asarray(cfg['environment']['model_home'],np.float32)
    limits=np.asarray(cfg['environment']['joint_limits'],np.float32)
    knees=[3,12];joint=1
    assert cfg['walking']['joint_names'][joint]=='left_hip_roll'
    data=[];rows=[];checks=[]
    def act(x):
        return actor(td('actor',torch.from_numpy(x[None])))[0].detach().numpy().copy()
    for ix,(group,role,w,entry) in enumerate(cases):
        folder=ROOT/'records/evaluations'/group
        params=read(ROOT/'configs/experiments'/(group.replace('-','_')+'.json'))
        assert params['models']['stand-and-base']==model
        assert params['upright_transfer']['blend_controls']==25
        b=read(folder/'collection.json')['branches'][role]
        loc=folder/role
        target,obs=motor(loc,b)
        log=read(verified(loc/'pivot-journal/dwell-events.json',b['dwell-events.json']))[str(w)]
        assert next(e['control'] for e in log if e['entry'])==entry
        swaps={e['control'] for e in log if e['knees']}
        h=np.zeros(14,np.float32);inputs=[]
        for t in range(51):
            k=entry+t;j=t+10
            x=obs[k-100,w].copy()
            prev=target[k-101,w];sent=target[k-100,w]
            np.testing.assert_array_equal(sent,a['target'][ix,j])
            np.testing.assert_array_equal(prev,a['before'][ix,j])
            np.testing.assert_array_equal(x[:6],a['obs'][ix,j])
            x[6:20]+=home-stand
            if k in swaps:h[knees]=prev[knees]-stand[knees]
            x[34:48]=h;x[48:]=0.
            inputs.append(x.copy())
            h=act(x)
            raw=stand+h
            def bound(y):return prev+np.clip(np.clip(y,*limits.T)-prev,-.04,.04)
            alpha=min(1.,(t+1)/25)
            low,high=[bound(bound(z)+alpha*(raw-bound(z)))[joint] for z in limits.T]
            assert low-2e-5<=sent[joint]<=high+2e-5
            only=bound(raw)[joint]
            if t>=24:assert abs(only-sent[joint])<2e-5
            rows.append(dict(tag=spec['labels'][ix],world=w,k=k,offset=t,weight=alpha,request=raw[joint],previous=prev[joint],
                stand_only=only,low=low,high=high,target=sent[joint],angle=a['q'][ix,j,joint],knee_rate=a['v'][ix,j,3],
                observed_knee_rate=x[23],wz=a['rate'][ix,j,2],observed_wz=x[2],updated_history=int(k in swaps)))
        data.append(np.array(inputs))
    for t in range(25):
        p=data[0][t];q=data[1][t]
        pred=act(p)[joint];ref=act(q)[joint]
        for name,sl in [('gyro',slice(0,3)),('gravity',slice(3,6)),('angles',slice(6,20)),('joint_rates',slice(20,34)),
                        ('history',slice(34,48)),('knee_only',23),('left_roll_only',21)]:
            new=p.copy();new[sl]=q[sl]
            checks.append(dict(k=355+t,offset=t,part=name,gap=pred-ref,after=act(new)[joint]-ref))
    table(out/'request.csv',rows);table(out/'sensitivity.csv',checks)
    np.savez_compressed(out/'inputs.npz',observations=np.array(data),stand=stand,limits=limits)
    print(len(rows),len(checks))
if __name__=='__main__':main()
