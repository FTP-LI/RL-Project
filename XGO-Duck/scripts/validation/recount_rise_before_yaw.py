"""Check head contacts, timing and the left hip intervention directly from archived rows."""
from pathlib import Path
import csv
OUT=Path(__file__).resolve().parents[2]/'records/reports/rise-before-yaw'
def rows(f):
    with f.open(encoding='utf8') as fh:return list(csv.DictReader(fh))
def main():
    cases=rows(OUT/'planned.csv')
    pairs=rows(OUT/'pairs.csv')
    assert len(cases)==11*3*48
    assert [x for x in cases if x['world'] in ('439','672')]==pairs
    assert all(int(x['head'])==(int(x['points'])>0) for x in cases)
    for w in ('439','672'):
        for arm in ('selected-first','selected-repeat','left-yaw'):
            t={int(x['k']):x for x in pairs if x['world']==w and x['arm']==arm}
            assert sorted(t)==list(range(330,378))
            t0=int(t[345]['entry'])
            assert t0==(352 if arm=='left-yaw' else 345)
            assert t[345]['head']==str(int(arm=='left-yaw'))
            assert all(x['left']==x['right']=='1' for k,x in t.items() if 345<=k<=352)
            assert int(t[t0]['head'])==0
            if arm=='left-yaw':
                assert next(k for k,x in t.items() if float(x['target_diff'])>.01)==345
                assert all(int(t[k]['head']) or float(t[k]['tilt'])>19 for k in range(345,352))
                if w=='672':assert float(t[348]['tilt'])>19 and not int(t[348]['head'])
            print(w,arm,'entry',t0,'head points',[t[k]['points'] for k in range(345,353)])
        assert min(int(x['command']) for x in rows(OUT.parent/'standing-left-yaw/delivery.csv') if x['world']==w and x['applied']=='1')==377
    print('PASS | 1584 signals | eligibility at 345 vs 352 | first correction 377')
if __name__=='__main__':main()
