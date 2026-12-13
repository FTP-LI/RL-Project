"""Replay the stand actor on recorded observations and isolate each memory substitution."""
import json
import numpy as np
import torch
from review_standing_transfer_repeatability import source, verified, read, motor, table, ROOT, window
from getup_release_coverage import actor_model
from getup_value_bootstrap import td

OUT=ROOT/'records/reports/rise-knee-history'

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    opts=read(ROOT/'configs/experiments/rise_knee_history.json')
    d,c,cfg,receipt=source(opts['archive'])
    verified(d/'collection.json',opts['source_sha256'])
    assert cfg['models']['stand-and-base']==opts['policy']
    actor=actor_model(opts['policy'])
    stand=np.asarray(cfg['policy_home']['stand-and-base'],np.float32)
    home=np.asarray(cfg['environment']['model_home'],np.float32)
    limits=np.asarray(cfg['environment']['joint_limits'],np.float32)
    knees=[cfg['walking']['joint_names'].index(side+'_knee') for side in ('left','right')]
    j=knees[0]
    assert cfg['upright_transfer']['blend_controls']==opts['verify_from']+1==25
    m=opts['step_limit_rad']
    rows=[]
    def predict(x,h):
        x=x.copy()
        x[6:20]+=home-stand
        x[34:48]=h
        x[48:]=0.
        return actor(td('actor',torch.from_numpy(x[None])))[0].detach().numpy().copy()
    for role in opts['roles']:
        b=c['branches'][role]
        folder=d/role
        events=read(verified(folder/'pivot-journal/dwell-events.json',b['dwell-events.json']))
        sent,obs=motor(folder,b)
        a=window(folder,b,331,435)
        for w in opts['worlds']:
            ev=events[str(w)]
            entry,=[x['control'] for x in ev if x['entry']]
            reset={x['control'] for x in ev if x['knees']}
            h=np.zeros(14,np.float32)
            gap=[]
            for t in range(opts['dt_range'][0],opts['dt_range'][1]+1):
                k=entry+t
                i=k-100
                prev=sent[i-1,w]
                actual=sent[i,w]
                x=obs[i,w]
                unmodified=predict(x,h)
                swap=len(gap)==3 and bool((np.diff(gap,axis=0)>.04).all(axis=0).any())
                assert swap==(k in reset),(role,w,t,k,reset,gap)
                history=h.copy()
                if swap:history[knees]=prev[knees]-stand[knees]
                h=predict(x,history) if swap else unmodified
                raw=stand+h
                alt=stand+unmodified
                def issue(y):
                    return prev+np.clip(np.clip(y,limits[:,0],limits[:,1])-prev,-m,m)
                full=t>=opts['verify_from']
                if full:
                    np.testing.assert_allclose(issue(raw)[knees],actual[knees],atol=opts['verify_tolerance_rad'],rtol=0,err_msg=str((role,w,t,k)))
                    gap.append(abs(raw[knees]-actual[knees]))
                    del gap[:-3]
                idx=k-331
                rows.append(dict(role=role,world=w,entry=entry,dt=t,k=k,replace=int(swap),
                    left_memory_target=history[j]+stand[j],left_raw=raw[j],prior=prev[j],target=actual[j],
                    measured=a['qpos'][idx,w,c['qpos_joint_addresses'][j]],left_raw_kept=alt[j],
                    limited=issue(raw)[j] if full else '',limited_kept=issue(alt)[j] if full else '',
                    right_raw=raw[knees[1]],right_target=actual[knees[1]],right_limited=issue(raw)[knees[1]] if full else '',
                    left_foot=int(a['original_feet'][idx,w,0]),right_foot=int(a['original_feet'][idx,w,1]),
                    angular_speed=np.linalg.norm(a['angular_velocity'][idx,w])))
            print(role,w,entry,'replace',sorted(k-entry for k in reset if k-entry<=60))
    table(OUT/'history.csv',rows)
    print('OK',len(rows),'rows',limits[knees])

if __name__=='__main__':main()
