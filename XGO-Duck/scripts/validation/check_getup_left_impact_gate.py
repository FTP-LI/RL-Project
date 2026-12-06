"""Recalculate both four-pose gates and fixed-case overlap; verify dose and shared entry."""
import argparse
import json
from pathlib import Path
import numpy as np
from analyze_getup_release_turn import ROOT,sha,read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    n=read(args.project)['goal_execution']['getup_left_impact_observer_retry']
    path=ROOT/n['collection']
    raw=read(path)
    assert sha(path)==n['collection_sha256'] and sha(ROOT/n['result'])==n['result_sha256']
    score=read(ROOT/n['result']);roles=score['roles']
    a,b,c=list(roles)
    assert [a,b,c]==['original-first','original-repeat','neck-reverse']
    fork=read(path.parent/'fork.json')
    assert sha(path.parent/'fork.json')==raw['fork_sha256']
    for role in roles:
        restore=path.parent/role/'restored-fork.json'
        assert sha(restore)==raw['branches'][role]['restore_sha256']
        assert read(restore)=={k:fork[k] for k in ('physical','controller_sha256')}
    logfile=path.parent/'hip-knee-targets.json'
    assert sha(logfile)==raw['dose_sha256']
    dose=read(logfile)
    (step,ids,values),=dose['rows']
    assert step==103 and dose['joints']==['neck_pitch'] and np.allclose(values,-.1)
    recovered=sorted(set(roles[c]['focus'])-(set(roles[a]['focus'])|set(roles[b]['focus'])))
    assert len(n['worlds'])==8 and set(recovered)<=set(n['worlds'])
    tables={}
    maintained=True
    for basis in ('requested','actual'):
        tables[basis]={}
        for pose in ('prone','supine','left-side','right-side'):
            counts=[[roles[r]['poses'][basis][pose][k] for k in ('timely_holds','episodes')] for r in roles]
            ok=all(counts[-1][0]*den>=num*counts[-1][1] for num,den in counts[:2])
            tables[basis][pose]=dict(counts=counts,maintained=ok)
            maintained &= ok
    passed=len(recovered)>=2 and maintained and roles[c]['poses']['functional_coverage_gate']
    assert [recovered,maintained,passed]==[score['recovered'],score['maintained'],score['eligible']]
    result=dict(roles=list(roles),entered=[v['entered'] for v in roles.values()],fixed_scenes=n['worlds'],
                fixed_exposed=sorted(set(ids)&set(n['worlds'])),recovered=recovered,
                posture=tables,maintained=maintained,eligible=passed,dose_count=len(ids),
                fork_sha256=raw['fork_sha256'],collection_sha256=sha(path),score_sha256=sha(ROOT/n['result']),
                total_transitions=raw['transitions'],learning_updates=raw['learning_updates'])
    (args.report/'gate.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__=='__main__':
    main()
