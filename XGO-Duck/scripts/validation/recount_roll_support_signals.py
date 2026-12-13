"""Recount first decisions without original physics, using only the published rows."""
from pathlib import Path
from collections import Counter
import csv
p=Path(__file__).resolve().parents[2]/"records/reports/roll-support-signals"
def read(name):
    with (p/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    rows=read('worlds.csv');groups=read('summary.csv')
    assert len(groups)==10 and len(rows)==8890
    imu=Counter();cases={}
    for g in groups:
        s=Counter()
        for r in rows:
            if (r['role'],r['method'])!=(g['role'],g['method']):continue
            a=int(r['reference']);b=int(r['test'])
            assert a<0 or b<=a
            v=('neither' if b<0 else 'extra') if a<0 else ('absent' if b<0 else 'early' if b<a else 'same')
            assert v==r['verdict']
            s[v]+=1
            key=(r['role'],int(r['world']))
            assert cases.setdefault(key,a)==a
            if r['method']=='imu':imu[v]+=1
        assert sum(s.values())==int(g['entered'])
        assert all(s[k]==int(g[k]) for k in ['same','extra','early','neither','absent'])
    x={(int(r["world"]),int(r["k"])):r for r in read('examples.csv')}
    assert len(x)==344 and len(cases)==1778
    assert x[893,671]['left']=='0' and x[893,671]['reference_hold']=='0'
    assert x[893,762]['reference_hold']=='91' and x[893,771]['reference_hold']=='100'
    assert float(x[1,762]['effective'])<330<float(x[1,762]['angle'])
    assert cases['selected-first',1]==-1 and cases['selected-first',893]==171
    print('PASS | 1778 entries | 8890 comparisons | ideal attitude + gyro',dict(imu))
if __name__=='__main__':main()
