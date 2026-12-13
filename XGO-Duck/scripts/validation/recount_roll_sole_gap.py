"""Check every scene's landing verdict and sole-contact confusion counts."""
import csv
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[2]/'records/reports'
p=root/'roll-sole-gap'
def rows(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    a=rows(p/'worlds.csv')
    ref={(x['role'],x['world']):x['reference'] for x in rows(root/'roll-support-signals/worlds.csv') if x['method']=='feet'}
    assert len(ref)==len(a)==1778
    assert all(x['reference']==ref[(x['role'],x['world'])] for x in a)
    stats=rows(p/'summary.csv')
    assert len(stats)==4
    for row in stats:
        name=row['method'];t=Counter()
        for x in a:
            if x['role']!=row['role']:continue
            truth=int(x['reference']);obs=int(x[name])
            key=('extra' if obs>=0 else 'neither') if truth<0 else ('absent' if obs<0 else 'early' if obs<truth else 'same')
            assert obs<=truth or truth<0
            t[key]+=1
        assert all(t[k]==int(row[k]) for k in ['same','early','extra','neither','absent'])
    print({k:sum(int(x[k]) for x in a) for k in ('tn','fp','fn','tp')})
    for r in rows(p/'example.csv'):
        assert int(r['guess'])==int(float(r['gap_mm'])<=1)
        if r['k']=='671':print(r)
    print('PASS | 1778 roll entries | 4 comparisons')
if __name__=='__main__':main()
