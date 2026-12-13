"""Rebuild release, target, two posture bases and promotion decisions with the standard library."""
import csv,json,hashlib
from pathlib import Path
folder=Path(__file__).resolve().parents[2]/'records/reports/standing-load-alignment'
def rows(name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def read(name):return json.loads((folder/(name+'.json')).read_bytes())
def main():
    assert __debug__
    result=read('comparison')
    assert not result['learning_updates'] and not result['hardware_io']
    f={152,176,223,297,404,428,439,677}
    runs=result['roles'];worlds=rows('worlds');groups=rows('postures');differences=rows('differences');trace=rows('trace')
    assert len(worlds)==2688 and len(groups)==24
    wins=[];scores=[];coverage=True
    for name,report in zip(runs,result['overview'],strict=True):
        sub={int(r['world']):r for r in worlds if r['role']==name}
        assert set(sub)==set(range(896))
        won={w for w,r in sub.items() if int(r['timely'])*int(r['terminal'])*int(r['roll'])}
        assert won=={w for w,r in sub.items() if int(r['complete'])}
        assert sorted(won&f)==report['fixed'] and len(won)==report['complete']
        wins.append(won)
        score={}
        for group in groups:
            if group['role']!=name:continue
            basis,pose=group['basis'],group['pose']
            part=[r for r in sub.values() if r[basis]==pose]
            assert len(part)==int(group['total'])
            for key in ('timely','terminal','roll','complete'):
                assert sum(int(r[key]) for r in part)==int(group[key])
            score[basis,pose]=int(group['timely'])
            if name==runs[-1]:coverage &= int(group['timely'])*100>=95*len(part)
        assert len(score)==8
        scores.append(score)
        changes={};flags=0;targets=0
        for e in differences:
            if e["role"]!=name:continue
            w=int(e["world"])
            before=min(float(e[t+'_solved']) for t in ('left','right'))>=.1
            after=min(float(e[t+'_refresh']) for t in ('left','right'))>=.1
            assert (before!=after)==bool(int(e['changed_gate']))
            flags+=int(before!=after)
            delta=float(e['sent'])-float(e['alternative'])
            assert abs(delta-float(e['delta']))<1e-6
            if int(e['changed_target']):
                assert abs(float(e['delta']))>1e-5
                targets+=1
                changes[w]=changes.get(w,0)+1
        assert sorted(changes)==report['changed_worlds'] and targets==report['target_changes'] and flags==report['foot_gate_changes']
        assert all(changes.get(w,0)==int(r["changed"]) for w,r in sub.items())
        for w in (439,672,677,531):
            frames=[r for r in trace if r['role']==name and int(r['world'])==w]
            assert [int(r['step']) for r in frames]==list(range(330,551))
            assert all(int(r['stable']) for r in frames[-150:])==bool(int(sub[w]['terminal']))
        print(name,len(won),'complete,',flags,'different thresholds,',targets,'target changes')
    a,b,c=wins
    assert sorted(c-(a|b))==result['gains'] and sorted((a&b)-c)==result['losses']
    assert sorted(a^b)==result['original_disagreement']
    retained=all(v>=max(scores[0][k],scores[1][k]) for k,v in scores[2].items())
    eligible=f-(a|b|set().union(*result['current_fixed']))
    gains=eligible&c&set(changes)
    assert sorted(eligible)==result['fixed_available'] and sorted(gains)==result['fixed_gains']
    assert retained==result['retained'] and coverage==result['coverage']
    assert bool(coverage and retained and len(gains)>=2)==result['diagnostic_gate']
    clip=read('clip')
    assert hashlib.sha256((folder/'handoff.mp4').read_bytes()).hexdigest()==clip['sha256']
    assert len(clip['steps'])==clip['frames'] and clip['fps']==12
    print('PASS 2688 cases and 24 posture counts. Training gate:',result['diagnostic_gate'])
if __name__=='__main__':main()
