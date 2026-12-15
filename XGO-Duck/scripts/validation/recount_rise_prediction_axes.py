"""Paired IMU diagnostics. The archived simulator is never advanced."""
import sys,json
import numpy as np
write='--write' in sys.argv
if write:sys.argv.remove('--write')
from recount_rise_prediction_gate import select,source as src
from recount_rise_policy_input import (base,meta,data,stand,knees,mount,rotate,up,transport,
    get_delays,feasible,envelope,direction,evaluate,TOL,digest,limits,names,read,save)
if write:sys.argv.append('--write')
cfg=json.loads((base/'configs/experiments/rise_prediction_axes.json').read_bytes())
for path,h in cfg['sources'].items():assert digest(base/path)==h
assert digest(base/'records/experiments/rise-prediction-axes/protocol.md')==cfg['protocol_sha256']
src.out=base/'records/reports/rise-prediction-axes'
prior=src.out.parent/'rise-prediction-gate'
archive={(int(r['world']),r['scene'],int(r['k'])):r for f in ['sign-frames','extra-frames'] for r in read(prior/(f+'.csv'))}
assert len(archive)==608

def stages(x,y,prev,support,alpha):
    # A common unknown offset includes the preblend contribution of the nominal getup path.
    raw=stand.astype(float)+y['action']
    zero=np.full(14,-100.)
    offset=alpha*raw
    return dict(raw=(raw,zero,-zero),blend=(offset,zero,-zero),bounded=(offset,*limits.T.astype(float)),
        slew=envelope(x,y['action'],prev,False,alpha),cmd=envelope(x,y['action'],prev,support,alpha))

def bounds(a,b,current,target):
    c0,l0,h0=current
    c1,l1,h1=target
    # Piecewise linear difference, so evaluate both endpoints and every clamp knot.
    grid=np.clip(np.stack([a,b,l0-c0,h0-c0,l1-c1,h1-c1]),a,b)
    diff=np.clip(grid+c0,l0,h0)-np.clip(grid+c1,l1,h1)
    low=diff.min(0);high=diff.max(0)
    return np.maximum(np.maximum(low,-high),0),np.maximum(abs(low),abs(high))

def prepare(w,j,t):
    n=t-349;i=meta['worlds'].index(w);arm=meta['order'][j]
    get=lambda key:data[key][j,:,i]
    prev=get('prev')[n].astype(float)
    samples=get('obs')[n-2:n+1];obs=samples[-1]
    support=not bool(get('head')[n]) and min(get('loads')[n,1:])>=.1
    offset=int(get('offset')[n]);assert offset>=0
    hist=get('policy')[n-1].copy()
    if offset>=27:
        gaps=abs(stand+get('policy')[n-3:n]-get('proposed')[n-3:n])[:,knees]
        if (np.diff(gaps,axis=0)>.04).all(axis=0).any():hist[knees]=prev[knees]-stand[knees]
    alpha=min(1.,(offset+1)/25)
    delays=get_delays(w,arm,t)
    continuous=all(get_delays(w,arm,t-h)[0]==1 for h in (1,2))
    assert delays==(1,1) and continuous
    rot=np.array(mount[str(w)])
    def ideal(h):
        return np.r_[rotate(rot,get('v')[h,3:6].astype(float)),-rotate(rot,up(get('q')[h,3:7].astype(float)))]
    reference=obs.copy();reference[:6]=obs[:6]-ideal(n-1)+ideal(n)
    truth=np.r_[get('v')[n,3:6],-up(get('q')[n,3:7].astype(float))]
    orig=get('received')[n].astype(float)
    raw=get('policy')[n]
    y0=evaluate(obs,hist,prev,support)
    assert np.max(abs(y0['action']-raw))<TOL
    a,b=feasible(prev,alpha,orig,*envelope(obs,raw,prev,support,alpha))
    target=stages(reference,evaluate(reference,hist,prev,support),prev,support,alpha)
    def compare(x):
        np.testing.assert_array_equal(x[6:],obs[6:])
        y=evaluate(x,hist,prev,support)
        stage=stages(x,y,prev,support,alpha)
        result={key:bounds(a,b,ch,target[key]) for key,ch in stage.items()}
        assert np.max(abs(result['raw'][0]-abs(y['action']-evaluate_ref)))<1e-6
        return result,int(direction(x)!=direction(truth))
    evaluate_ref=target['raw'][0]-stand
    return samples,delays,continuous,compare,alpha

def active(samples,delays,continuous):
    x=transport(samples[-1],samples[-2],delays)
    return bool(select(samples,delays,continuous) and direction(x)*direction(samples[-1])>0),x

def run():
    focus=[];windows=[];detail=[]
    for w,left,right in cfg['windows']:
        for j,arm in enumerate(meta['order']):
            rows=[]
            for t in range(left,right+1):
                samples,delay,cont,compare,alpha=prepare(w,j,t)
                old=samples[-1];on,pred=active(samples,delay,cont)
                check=archive[w,arm,t]
                assert int(on)==int(check['fired'])
                both=pred if on else old
                gyro=old.copy();gyro[:3]=both[:3]
                gravity=old.copy();gravity[3:6]=both[3:6]
                for label,x in [('old',old),('gyro',gyro),('gravity',gravity),('both',both)]:
                    outcome,wrong=compare(x)
                    rec=dict(world=w,scene=arm,k=t,mode=label,fired=int(on),alpha=alpha,wrong=wrong)
                    for key,(lo,hi) in outcome.items():
                        rec[key+'_min']=float(lo.mean());rec[key+'_max']=float(hi.mean())
                    if label in ('old','both'):
                        tag='old' if label=='old' else 'new'
                        assert int(check[tag+'_wrong'])==wrong
                        for key,alt in [('raw_min','raw'),('cmd_min','lo'),('cmd_max','hi')]:
                            assert abs(rec[key]-float(check[tag+'_'+alt]))<1e-7
                    if 374<=t<=379:
                        detail.append(rec)
                        for joint in ('left_ankle','head_roll'):
                            u=names.index(joint)
                            pt=dict(world=w,scene=arm,k=t,joint=joint,mode=label,fired=int(on),alpha=alpha)
                            for key,(lo,hi) in outcome.items():
                                pt[key+'_min']=lo[u];pt[key+'_max']=hi[u]
                            focus.append(pt)
                    rows.append(rec)
            for mode in ('old','gyro','gravity','both'):
                allrows=[r for r in rows if r['mode']==mode]
                fired=[r for r in allrows if r['fired']]
                mean=lambda k:np.mean([r[k] for r in fired]) if fired else ''
                windows.append(dict(world=w,start=left,last=right,scene=arm,mode=mode,fired=len(fired),
                    wrong=sum(r['wrong'] for r in allrows),raw=mean('raw_min'),low=mean('cmd_min'),high=mean('cmd_max')))
    assert len(focus)==768 and len(detail)==384 and len(windows)==192
    save('focus.csv',focus);save('stages.csv',detail);save('windows.csv',windows)
    print('Verified 608 states, 48 windows','focus rows',len(focus))

if __name__=='__main__':run()
