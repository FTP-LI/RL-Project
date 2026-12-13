"""Factor the standing policy's left knee output on fixed recorded inputs."""
import csv,math
import numpy as np
import torch
from review_standing_transfer_repeatability import source,verified,read,motor,table,ROOT
from getup_release_coverage import actor_model
from getup_value_bootstrap import td

OUT=ROOT/'records/reports/rise-knee-inputs'

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    p=read(ROOT/'configs/experiments/rise_knee_inputs.json')
    opts=read(verified(ROOT/p['parent'],p['parent_sha256']))
    d,c,cfg,_=source(opts['archive'])
    verified(d/'collection.json',opts['source_sha256'])
    actor=actor_model(opts['policy'])
    stand=np.asarray(cfg['policy_home']['stand-and-base'],np.float32)
    home=np.asarray(cfg['environment']['model_home'],np.float32)
    j=cfg['walking']['joint_names'].index('left_knee')
    with verified(OUT.parent/'rise-knee-history/history.csv',p['history_sha256']).open() as f:
        records={(v['role'],int(v['world']),int(v['dt'])):v for v in csv.DictReader(f)}
    rows=[];values=[];obsrows=[]
    for role in opts['roles']:
        sent,obs=motor(d/role,c['branches'][role])
        for w in opts['worlds']:
            h=np.zeros(14,np.float32)
            xs={}
            for t in range(25):
                saved=records[role,w,t]
                k=int(saved['k'])
                assert not int(saved['replace'])
                x=obs[k-100,w].copy()
                x[6:20]+=home-stand
                x[34:48]=h
                x[48:]=0.
                h=actor(td('actor',torch.from_numpy(x[None])))[0].detach().numpy().copy()
                np.testing.assert_allclose(stand[j]+h[j],float(saved['left_raw']),rtol=0,atol=2e-5)
                xs[t]=x
                if t>=19:
                    obsrows.append(dict(role=role,world=w,dt=t,k=k,**{f'x{i}':v for i,v in enumerate(x[:48])}))
            for a,b in p['pairs']:
                X=np.repeat(xs[a][None],32,axis=0)
                for i,(lo,hi) in enumerate(p['groups'].values()):
                    X[(np.arange(32)&(1<<i))!=0,lo:hi]=xs[b][lo:hi]
                y=(actor(td('actor',torch.from_numpy(X)))[:,j]+stand[j]).numpy().astype(float)
                for i,t in [(0,a),(31,b)]:
                    assert abs(y[i]-float(records[role,w,t]['left_raw']))<p['additivity_rad']
                key=dict(role=role,world=w,start=a,end=b)
                values.append(dict(**key,**{f'm{i}':v for i,v in enumerate(y)}))
                factors={}
                for i,name in enumerate(p['groups']):
                    bit=1<<i
                    factors[name]=sum((y[m|bit]-y[m])/(5*math.comb(4,m.bit_count())) for m in range(32) if not m&bit)
                assert abs(sum(factors.values())-(y[31]-y[0]))<p['additivity_rad']
                rows.append(dict(**key,delta=y[31]-y[0],**factors))
                if b-a==5:print(role,w,*[round(float(v),3) for v in (y[31]-y[0],*factors.values())])
    for file,data in [('factors',rows),('mixtures',values),('inputs',obsrows)]:table(OUT/(file+'.csv'),data)
    print('OK',len(rows),len(values)*32,len(obsrows))
if __name__=='__main__':main()
