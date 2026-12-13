"""Recompute all group denominators and the actual change from portable records."""
import json,csv,statistics,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-neck-support-step'
def rows(file):return list(csv.DictReader((OUT/file).open()))
def main():
    obs=rows('worlds.csv');summary=rows('summary.csv');case=rows('cases.csv')
    gate=json.loads((OUT/'decision.json').read_bytes())
    assert len(obs)==5331 and len(summary)==12
    for role,n in [('selected-first',889),('selected-repeat',888)]:
        data=gate['results'][role]
        arms=['control-a','control-b','pulse']
        maps=[]
        for arm in arms:
            proof=data['source'][arm]
            assert proof['snapshot']==data['source']['control-a']['snapshot']
            assert proof['solver']==820 and proof['snapshot']['physical']['counters']==[624,3120]
            v={r['world']:r for r in obs if r['role']==role and r['arm']==arm}
            assert len(v)==n
            maps.append(v)
            for group in ('all','forward'):
                sub=[z for z in v.values() if group=='all' or z['forward']=='1']
                line,=[z for z in summary if z['role']==role and z['arm']==arm and z['group']==group]
                assert len(sub)==int(line['n'])
                assert sum(int(z['on625']) for z in sub)==int(line['contact'])
                assert sum(int(z['done']) for z in sub)==int(line['done'])
                assert abs(statistics.mean(float(z['miss_to646']) for z in sub)-float(line['mean_missed']))<1e-6
        a,b,t=maps
        assert a.keys()==b.keys()==t.keys()
        for w in t:
            assert a[w]['neck624']==b[w]['neck624']==t[w]['neck624']
            assert a[w]['target']==b[w]['target']
            assert abs((float(t[w]['target'])-float(a[w]['target']))-.02)<1e-6
        for col,pre in [('on625',''),('done','final_')]:
            for suffix,changed in [('gained','1'),('lost','0')]:
                assert sorted(int(w) for w in t if t[w][col]==changed and a[w][col]==b[w][col]!=changed)==data[pre+suffix]
        print(role,'common gains/losses',len(data['final_gained']),len(data['final_lost']))
        assert not data['passed']
    for w in ('175','236'):
        for arm in arms:
            tr=[r for r in case if r['role']=='selected-first' and r['world']==w and r['arm']==arm]
            assert [int(r['k']) for r in tr]==list(range(624,671))
            assert (float(tr[-1]['peak_so_far'])>=330)==((arm=='pulse')==(w=='175'))
    clip=json.loads((OUT/'clip.json').read_bytes())
    assert clip['frames']==47 and clip['sha256']==hashlib.sha256((OUT/'support.mp4').read_bytes()).hexdigest()
    assert not gate['passed']
    print('PASS 5331 matched records, 12 groups, 47 frames. Keep original controller.')
if __name__=='__main__':main()
