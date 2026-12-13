"""Read the public mismatch and threshold tables without simulation dependencies."""
from pathlib import Path
import csv,itertools
D=Path(__file__).resolve().parents[2]/'records/reports/standing-support-clock'
def rows(name):
    with (D/(name+'.csv')).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    assert __debug__
    stats=rows('population');changes=rows('mismatch');details=rows('timing');checks=0
    assert len(stats)==6 and len(details)==83*4*3
    for x in stats:
        if x['group']!='all':continue
        role=x['role']
        assert int(x['foot_samples'])==83*896*2
        packet=[r for r in changes if r['role']==role]
        assert len(packet)==int(x['flags_different'])
        assert all(r["found"]!=r["after_found"] for r in packet)
        assert sum(int(r['found'])==0 and float(r['after'])>=.10 for r in packet)==int(x['marked_off_load_ge_010'])
        targets=rows(role+'-threshold')
        expected,=[r for r in stats if r['role']==role and r['group']=='planned']
        assert len(targets)==int(expected['dual_threshold_changed'])
        for r in targets:
            pre=min(float(r[t+'_pre']) for t in ('left','right'))
            post=min(float(r[t+'_post']) for t in ('left','right'))
            assert (pre>=.1)!=(post>=.1)
        checks+=len(targets)
        for world in ('439','672','677'):
            events=[r for r in details if r['role']==role and r['world']==world and int(r['k'])>=int(r['entry'])]
            def first(fn):
                for yes,group in itertools.groupby(events,fn):
                    t=list(group)
                    if yes and len(t)>=3:return int(t[0]['k'])
            print(role,world,'yaw',first(lambda r:float(r['yaw_rate'])< -1),'gap',first(lambda r:r['left']=='0' or r['right']=='0'))
    brake=rows('brake')
    assert len(brake)==9 and sum(abs(float(r['right_delta']))>1e-5 for r in brake)==4
    print('PASS',len(changes),'foot flags and',checks,'planned threshold differences')
if __name__=='__main__':main()
