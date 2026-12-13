"""Recount using the portable tables alone, including the original challenge and both current repeats."""
import json,csv
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'records/reports/standing-hip-tracking'
def table(name):return list(csv.DictReader((OUT/name).open()))
def main():
    raw=table('observations.csv');events=table('events.csv')
    assert len(events)==66 and len(raw)==6666
    by={}
    for line in raw:by.setdefault((line['stage'],line['role'],line['world']),[]).append(line)
    assert len(by)==66
    for v in events:
        seq=by[v['stage'],v['role'],v['world']]
        assert [int(t['k'])-int(v['entry']) for t in seq]==list(range(101))
        assert all(abs(float(t['lp_prior'])-float(t['lp_angle'])-float(t['lp_lead']))<1e-6 for t in seq)
        def first(test,start=0,end=55):
            return next((i for i in range(start,end+1) if test(seq[i])),None)
        def lead(t):return t['left']==t['right']=='1' and float(t['lp_lead'])>.16 and float(t['lp_next'])>float(t['lp_prior'])
        def yaw(t):return abs(float(t['yaw']))>1
        for name,val in [('first_lead',first(lead)),('lead_24_55',first(lead,24)),('yaw_onset',first(yaw))]:
            assert v[name]==('' if val is None else str(val))
        if v['world']=='677':
            assert first(lead)==19 and first(yaw) in (7,9)
            assert first(lambda t:float(t['lp_lead'])<-.08)==5
            assert first(lambda t:float(t['lp_next'])-float(t['lp_prior'])>.005)==13
    for stage in sorted({r['stage'] for r in events}):
        group=[r for r in events if r['stage']==stage]
        for ok in ['0','1']:
            sub=[r for r in group if r['hold']==ok]
            print(stage,'hold',ok,'late leads',sum(bool(r['lead_24_55']) for r in sub),'of',len(sub))
    fixed={152,176,223,297,404,428,439,677}
    case=json.loads((OUT/'challenge.json').read_bytes())
    old=case['historical']
    covered=set().union(*(v['fixed'] for k,v in old.items() if k!='second-dwell'))
    assert (set(old['second-dwell']['fixed'])-covered)=={176,677}
    a,b=map(set,case['current'])
    assert len(a)==len(b)==7 and a|b==fixed and len(a&b)==6
    assert case['capture']['expected']==case['capture']['observed']
    print('PASS 66 handoffs, 6666 samples. Current common gain capacity:',len(fixed-(a|b)))
if __name__=='__main__':main()
