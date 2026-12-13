"""Recheck published tables using only the Python standard library."""
import csv,json,hashlib,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-head-slew'
def rows(name):return list(csv.DictReader((OUT/name).open()))
def main():
    cases=rows('worlds.csv');sample=rows('signals.csv');slow=rows('case-782.csv')
    proof=json.loads((OUT/'audit.json').read_bytes())['proof']
    scores=[]
    for name in ('timer-a','timer-b','head-slew'):
        assert proof[name]['snapshot']==proof['timer-a']['snapshot'] and proof[name]['solver']==1300
        sub=[r for r in cases if r['arm']==name]
        assert len({r['world'] for r in sub})==len(sub)==892
        good={r['world'] for r in sub if int(r['early'])}
        assert len(good)==883 and good-{r['world'] for r in sub if int(r['landed'])}=={'782'}
        assert {r['world'] for r in sub if int(r['lost'])}=={'782'}
        practice=[r for r in sample if r['arm']==name]
        assert len(practice)==130
        for row in practice:
            old,want,actual=map(float,(row['old'],row['requested'],row['actual']))
            expect=old+max(-.04,min(.04,want-old)) if name=='head-slew' else want
            assert abs(actual-expect)<1e-6
        trouble=[r for r in slow if r['arm']==name]
        assert [int(r['k']) for r in trouble]==list(range(686,816))
        value=next(r for r in sub if r['world']=='782')
        assert sum(r['left']=='0' or r['right']=='0' for r in trouble)==int(value['lost'])
        if name=='head-slew':assert max(float(r['jump']) for r in sub)<.040001
        score=[statistics.median(float(r[k]) for r in sub) for k in ['jump','head','gyro10']]
        print(name,[round(x,5) for x in score],value['lost'],trouble[-1]['dwell'])
        scores.append(score)
    assert all(scores[2][i]<min(scores[0][i],scores[1][i]) for i in (0,1))
    assert scores[2][2]>max(scores[0][2],scores[1][2])
    clip=json.loads((OUT/'clip.json').read_bytes())
    assert hashlib.sha256((OUT/'switch.mp4').read_bytes()).hexdigest()==clip['sha256']
    print('PASS 2676 records, 882/883 by step 815 for all three. Do not promote.')
if __name__=='__main__':main()
