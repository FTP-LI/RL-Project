"""Recompute the first three-step pressure events from the published CSV in plain Python."""
import csv
from pathlib import Path


def main():
    path=Path(__file__).resolve().parents[2]/'records/reports/getup-pivot-pressure-response/pressure-by-control.csv'
    with path.open() as f:table=list(csv.DictReader(f))
    assert len(table)==604
    for role in ('selected-first','selected-repeat'):
        rows=[r for r in table if r['role']==role and r['world']=='428']
        assert [int(r['control']) for r in rows]==list(range(175,326))
        for r in rows:
            feet=float(r['left_bw'])+float(r['right_bw'])
            assert feet>=0 and (feet==0)==(r['feet_fore_mm']=='')
        def first(condition):
            return next(int(rows[i]['control']) for i in range(len(rows)-2) if all(condition(x) for x in rows[i:i+3]))
        h=first(lambda r:float(r['head_bw'])>.5)
        f=first(lambda r:float(r['left_bw'])+float(r['right_bw'])==0)
        assert (h,f)==(207,244)
        print(role,'head > 0.5 BW:',h,'both feet unloaded:',f,'feet CoP at step 299:',rows[299-175]['feet_fore_mm'],'mm')


if __name__=='__main__':main()
