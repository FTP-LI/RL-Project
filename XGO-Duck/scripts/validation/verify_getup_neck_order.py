"""Verify three restores, one pulse, signed neck response and both admission tables."""
import json
import numpy as np
from analyze_getup_neck_order import KEY,OUT,ROOT,read,sha,first

def verify():
    node=read(ROOT/'project.json')['goal_execution'][KEY]
    path=ROOT/node['collection'];score=ROOT/node['result']
    assert sha(path)==node['collection_sha256'] and sha(score)==node['result_sha256']
    raw=read(path);folder=path.parent;report=read(score);plan=read(folder/'protocol.json')
    roles=plan['standing_pair']['roles'];stats=report['roles'];series=read(OUT/'formal-series.json')
    decision=read(OUT/'decision.json');assert plan['left_hip']==decision['setting']
    for name,h in decision['evidence'].items():assert sha(OUT/name)==h
    fork=read(folder/'fork.json');assert sha(folder/'fork.json')==raw['fork_sha256'] and fork['physical']['counters']==[100,500]
    for role in roles:
        b=raw['branches'][role];restore=folder/role/'restored-fork.json';assert sha(restore)==b['restore_sha256']
        assert read(restore)=={k:fork[k] for k in ('physical','controller_sha256')}
    dose=folder/'hip-knee-targets.json';assert sha(dose)==raw['dose_sha256']
    log=read(dose);[(k,ids,delta)]=log['rows'];assert k==103 and np.allclose(delta,.1) and log['joints']==['neck_pitch']
    rows={};outcomes={};followup={}
    for w in ('297','677'):
        a=[series[r][w] for r in roles]
        assert int(w) in ids
        pick=lambda field:np.array([[frame[field][0] for frame in arm] for arm in a])
        target=pick('target');speed=pick('speed');moment=pick('left_moment')
        for orig in range(2):
            # Near the fork there is small solver variation across original repeats.
            assert abs(target[2,30]-target[orig,30]-.1)<.001
        out=np.maximum(-moment,0)
        def onset(values,threshold,start):
            # Clear BOTH original runs by threshold in the same direction for 3 frames.
            diff=values[-1]-values[:-1]
            signed=np.where(np.all(diff>=threshold,axis=0),1,np.where(np.all(diff<=-threshold,axis=0),-1,0))
            pos=first(signed[start:]==1);neg=first(signed[start:]==-1)
            hits=[(n,sign) for n,sign in ((pos,1),(neg,-1)) if n is not None]
            if not hits:return None
            n,sign=min(hits);return dict(ms=(start+n+1)*2,sign=sign)
        left=onset(out,.005,30)
        delta=.002*np.cumsum(out[2]-out[:2],axis=1)
        idx=np.flatnonzero(~np.all(delta>0,axis=0))
        t=np.arange(1,delta.shape[1]+1)*2
        permanent=int(t[idx[-1]+1]) if len(idx) and idx[-1]+1<len(t) else None
        followup[w]=dict(permanent_excess_ms=permanent,landmarks=[dict(end_ms=int(ms),delta_outward_impulse=delta[:,j].tolist()) for j,ms in enumerate(t) if ms in (80,82,84,94,100,110,120,130,140,160,180,208)])
        impulse=.002*out.sum(axis=1)
        rows[w]=dict(target60=target[:,30].tolist(),speed80=speed[:,39].tolist(),angle80=pick('angle')[:,39].tolist(),
                     speed_onset=onset(speed,.1,30),left_outward_onset=left,endpoint_speed=speed[:,-1].tolist(),
                     outward_impulse=impulse.tolist(),net_outward_impulse=(-.002*moment.sum(axis=1)).tolist())
    (OUT/'impulse-followup.json').write_text(json.dumps(followup,indent=2)+'\n')
    recovered=sorted(set(stats[roles[-1]]['focus']).difference(*(stats[r]['focus'] for r in roles[:2])))
    for w in node['worlds']:
        outcomes[w]=[w in stats[r]['focus'] for r in roles]
    kept=True;rates={}
    for basis in ('requested','actual'):
        rates[basis]={}
        for pose in ('prone','supine','left-side','right-side'):
            m=[stats[r]['poses'][basis][pose] for r in roles]
            assert all(x['rate']==x['timely_holds']/x['episodes'] for x in m)
            kept &= m[-1]['rate']>=max(x['rate'] for x in m[:2])
            rates[basis][pose]=[[x['timely_holds'],x['episodes']] for x in m]
    assert kept==report['maintained'] and recovered==report['recovered']
    assert report['eligible']==(len(recovered)>=2 and kept and stats[roles[-1]]['poses']['functional_coverage_gate'])
    (OUT/'verification.json').write_text(json.dumps(dict(fork_sha256=sha(folder/'fork.json'),collection=sha(path),exposed=len(ids),
        fixed_exposed=sorted(set(ids)&set(node['worlds'])),fixed_outcomes=outcomes,recovered=recovered,maintained=kept,eligible=report['eligible'],cases=rows,rates=rates),indent=2)+'\n')
if __name__=='__main__':verify()

