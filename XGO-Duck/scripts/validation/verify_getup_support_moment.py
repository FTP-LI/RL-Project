"""Cross-check the formal trial's single dose, restore, contact and recovery outcomes."""
import json
import numpy as np
from analyze_getup_support_moment import OUT,ROOT,read,sha

def verify():
    node=read(ROOT/'project.json')['goal_execution']['getup_support_moment']
    src=ROOT/node['collection'];score=ROOT/node['result']
    assert sha(src)==node['collection_sha256'] and sha(score)==node['result_sha256']
    folder=src.parent;raw=read(src);plan=read(folder/'protocol.json');report=read(score)
    roles=plan['standing_pair']['roles'];joint=plan['walking']['joint_names'].index('head_pitch')
    dose=folder/'hip-knee-targets.json';assert sha(dose)==raw['dose_sha256'];log=read(dose)
    [(k,ids,dx)]=log['rows'];assert k==101 and log['joints']==['head_pitch'] and np.allclose(dx,-.025)
    fork=read(folder/'fork.json');assert fork['physical']['counters']==[100,500] and sha(folder/'fork.json')==raw['fork_sha256']
    decision=read(OUT/'decision.json')
    assert decision['setting']==plan['left_hip'] and decision['mechanism_sha256']==sha(OUT/'probe-mechanism.json')
    end=read(OUT/'formal-momentum.json');timelines=read(OUT/'formal-timeline.json')
    rows={}
    for role in roles:
        sub=folder/role;b=raw['branches'][role]
        assert read(sub/'restored-fork.json')=={key:fork[key] for key in ('physical','controller_sha256')}
        target=sub/'pre-roll-standing.npz';assert sha(target)==b['standing_sha256']
        with np.load(target) as z:t=z['actual_target'][1,:,joint]
        path=sub/'native-load-torque.npz';assert sha(path)==b['native_sha256']
        with np.load(path) as z:
            mask=z['control']>=100;worlds=list(z['worlds']);q=z['sample_qpos'][mask]
            np.testing.assert_array_equal(z['control'][mask],np.repeat(np.arange(100,160),10))
        rows[role]={}
        for w in ('297','677'):
            a=timelines[role][w];first=next(x for x in a if x['head_N'][0]>.001)
            i=worlds.index(int(w))
            rows[role][w]=dict(target101=float(t[int(w)]),angle40=float(q[19,i,raw['qpos_joint_addresses'][joint]]),first_head_ms=first['ms'],first_head_N=first['head_N'][0],first_head_Nm=first['head_Nm'][0],endpoint_speed=end[role][w]['speed_deg_s'][0][0])
    for w in ('297','677'):
        assert int(w) in ids and abs(rows[roles[-1]][w]['target101']-rows[roles[0]][w]['target101']+.025)<.001
    stats=report['roles'];recovered=sorted(set(stats[roles[-1]]['focus']).difference(*(stats[r]['focus'] for r in roles[:2])))
    rates={};kept=True
    for basis in ('requested','actual'):
        rates[basis]={}
        for pose in ('prone','supine','left-side','right-side'):
            metrics=[stats[r]['poses'][basis][pose] for r in roles]
            for m in metrics:assert m['timely_holds']/m['episodes']==m['rate']
            kept &= metrics[-1]['rate']>=max(m['rate'] for m in metrics[:2])
            rates[basis][pose]=[[m['timely_holds'],m['episodes']] for m in metrics]
    assert recovered==report['recovered'] and kept==report['maintained']
    assert report['eligible']==(len(recovered)>=2 and kept and stats[roles[-1]]['poses']['functional_coverage_gate'])
    (OUT/'verification.json').write_text(json.dumps(dict(fork_sha256=sha(folder/'fork.json'),exposed=len(ids),fixed_exposed=sorted(set(ids)&set(node['worlds'])),roles=rows,rates=rates,common_recovered=recovered,maintained=kept,eligible=report['eligible']),indent=2)+'\n')
if __name__=='__main__':verify()

