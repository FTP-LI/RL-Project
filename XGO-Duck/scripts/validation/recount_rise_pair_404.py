"""Recompute separation times from all original-controller branches, preserving each case."""
from pathlib import Path
import csv
P=Path(__file__).resolve().parents[2]/'records/reports/rise-pair-404'
def load(f):
    with (P/f).open(encoding='utf8') as a:return list(csv.DictReader(a))
def main():
    a=load('joints.csv');b=load('body.csv')
    assert len(a)==11928 and len(b)==852
    assert all(abs(float(r['target'])-float(r['measured'])-float(r['error']))<2e-6 for r in a)
    key=lambda r:(r['run'],r['role'],r['world'])
    for e in load('events.csv'):
        t=[i for i in b if key(i)==key(e) and int(i['dt'])>=0]
        assert len(t)==61
        for k,cond in [('over20',lambda x:float(x['tilt'])>20),('right_off',lambda x:x['right']=='0'),('left_off',lambda x:x['left']=='0')]:
            assert next((i['dt'] for i in t if cond(i)),'')==e[k]
    values={}
    for r in a:
        group='OK' if r['world']=='404' and r['run']=='rise-route-replay' else r['world']
        values.setdefault((r['joint'],int(r['dt']),group),[]).append(r)
    for check in [('404',),('404','439'),('404','439','677')]:
        for field in ('target','measured','error'):
            events=[]
            for joint in {r['joint'] for r in a if any(m in r['joint'] for m in ('hip','knee','ankle'))}:
                time=0
                for dt in range(36):
                    bad=[float(r[field]) for w in check[:2] for r in values[joint,dt,w]]
                    ok=[float(r[field]) for w in ('OK',)+check[2:] for r in values[joint,dt,w]]
                    sign=1 if min(bad)-max(ok)>.02 else -1 if min(ok)-max(bad)>.02 else 0
                    time=time+sign if time*sign>=0 and sign else sign
                    if abs(time)==3:
                        events.append((dt-2,joint,sign));break
            print(check,field,sorted(events)[:2])
    for r in a:
        if r['dt']=='19' and r['joint']=='left_knee':
            diff=float(r['next_target'])-float(r['measured'])
            expected=r['world']=='439' or (r['world']=='404' and r['run']=='rise-neck-first')
            assert (diff>.02 and float(r['next_target'])>float(r['target']))==expected
    print('PASS | 12 original traces | 852 postures | 11928 joint rows')
if __name__=='__main__':main()
