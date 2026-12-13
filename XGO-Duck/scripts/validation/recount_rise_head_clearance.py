"""Check the recorded entry instants and common recovery opportunities using Python only."""
import csv
from pathlib import Path
P=Path(__file__).resolve().parents[2]/'records/reports'
OUT=P/'rise-head-clearance'
def rows(f):
    with f.open(encoding='utf-8-sig') as src:return list(csv.DictReader(src))
def check():
    total=diff=0
    for run in ['standing-left-yaw','standing-support-clock']:
        a=rows(OUT/(run+'.csv'))
        assert len(a)==132
        groups={(r['world'],r['arm']) for r in a}
        assert len(groups)==6
        for w,arm in sorted(groups):
            v=[r for r in a if r['world']==w and r['arm']==arm]
            assert [int(x['k']) for x in v]==list(range(331,353))
            first=int(v[0]['earliest'])
            assert first==int(v[0]['skip_step'])+25=={'439':344,'672':345}[w]
            ok=[]
            for x in v:
                total+=1
                if (int(x['points'])>0)!=(float(x['gap_mm'])<0):
                    assert abs(float(x['gap_mm']))<.001
                    diff+=1
                if run=='standing-support-clock':
                    if int(x['k'])<=int(x['entry']):
                        assert min(float(x[k]) for k in ('left_bw','right_bw'))>=.10
                else:assert 'left_bw' not in x
                if int(x['k'])>=first and int(x['points'])==0 and float(x['tilt_deg'])<=19 and float(x['height_m'])>=.11916 and float(x['gyro'])<=1:
                    ok.append(int(x['k']))
            assert ok[0]==int(v[0]['entry']),(run,w,arm,ok)
    assert diff==4
    print(total,'measurements;',diff,'mesh sign exceptions')
    fixed={152,176,223,297,404,428,439,677}
    route=rows(P/'walk-stance-route/rise.csv')
    restored=rows(P/'standing-left-yaw/worlds.csv')
    for study,expected in [('online_standing_transfer',set()),('walk_stance_route',{404,439}),('standing-left-yaw',{677})]:
        source=restored if study=='standing-left-yaw' else [r for r in route if r['source']==study]
        misses=[]
        for role in ('selected-first','selected-repeat'):
            scene={int(x['world']):x for x in source if x['role']==role and int(x['world']) in fixed}
            assert scene.keys()==fixed
            misses.append({w for w,x in scene.items() if x.get('complete',x.get('passed'))=='0'})
        assert misses[0]&misses[1]==expected
        print(study,sorted(misses[0]),sorted(misses[1]),'common',sorted(expected))
    print('PASS | 12 entry instants | 3 paired audits')
if __name__=='__main__':check()
