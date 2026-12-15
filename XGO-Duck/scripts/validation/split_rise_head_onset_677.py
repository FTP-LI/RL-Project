"""Reconstruct the 439 left and right foot angular impulses during the first four commands."""
from analyze_rise_spin_reversal import components,cross,check
from response_rise_knee_brake_probe import read,load,out as prior,table
import numpy as np
out=prior.parent/'rise-head-onset-677'
meta=read(prior/'receipt.json')
z=load('439',meta)
raw=[components(z,i) for i in range(4)]
timed=[];parts=[]
for a,b in [(0,1),(3,2)]:
    pair=meta['order'][a][-1]
    assert meta['order'][b][-1]==pair
    expected,=[r for r in table('differences.csv') if r['tag']=='439' and r['pair']==pair]
    for foot in ('left','right'):
        x,y=[raw[i][0][foot] for i in (a,b)]
        assert x['load'][:20].min()>0 and y['load'][:20].min()>0
        p=(y['p']+x['p'])/2;f=(y['f']+x['f'])/2
        df=y['f']-x['f'];dp=y['p']-x['p']
        fw=-p[:,1]*df[:,0];side=p[:,0]*df[:,1]
        lever=cross(dp,f);internal=y['couple']-x['couple']
        delta=y['torque']-x['torque']
        np.testing.assert_allclose((fw+side+lever+internal)[:20],delta[:20],atol=1e-7)
        np.testing.assert_allclose(delta[:20].sum()*.004,float(expected[foot+'_first_80ms_mNms']),atol=1e-6)
        for i in range(20):
            assert z['ticks'][a,i]==z['ticks'][b,i]==367+i//5
            timed.append(dict(pair=pair,foot=foot,k=367+i//5,ms=4*(i+1),
                prior_contacts=int(z['count'][a,i]),test_contacts=int(z['count'][b,i]),
                base_forward=x['f'][i,0],test_forward=y['f'][i,0],base_side=x['f'][i,1],test_side=y['f'][i,1],
                base_x_mm=x['p'][i,0],test_x_mm=y['p'][i,0],base_y_mm=x['p'][i,1],test_y_mm=y['p'][i,1],
                base_normal=x['load'][i],test_normal=y['load'][i],base=x['torque'][i],test=y['torque'][i],
                forward_term=fw[i],side_term=side[i],lever=lever[i],couple=internal[i],delta=delta[i]))
        for j in range(5):
            interval=slice(j*5,j*5+5) if j<4 else slice(0,20)
            parts.append(dict(pair=pair,foot=foot,k=367+j if j<4 else 'all',
                **{k:.004*v[interval].sum() for k,v in dict(forward=fw,side=side,lever=lever,couple=internal,delta=delta).items()}))
check(out/'foot439.csv',timed);check(out/'impulse439.csv',parts)
print('Verified',len(timed),'foot comparisons, 4 paired 80ms integrals and per-tick terms')
