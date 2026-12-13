"""Check the exact foot handover without requiring simulation software."""
from pathlib import Path
import csv

out=Path(__file__).resolve().parents[2]/'records/reports/roll-transfer-450'
with (out/'landing.csv').open() as fp:
    data=list(csv.DictReader(fp))
for arm in ['original-a','original-b','candidate-a','candidate-b']:
    cases={int(r['ms']):r for r in data if r['arm']==arm}
    assert list(cases)==list(range(621,922))
    for t in range(640,921,20):
        assert bool(int(cases[t]['ground_end']))==(int(cases[t+1]['contacts'])>0)
    empty=[i for i in range(805,866) if not int(cases[i]['contacts'])]
    assert empty==list(range(min(empty),max(empty)+1))
    before=min(empty)-1
    after=max(empty)+1
    latest=[max(i for i in range(621,before+1) if float(cases[i][side+'_bw'])>.01) for side in ['left','right']]
    first=[min(i for i in range(after,922) if float(cases[i][side+'_bw'])>.01) for side in ['left','right']]
    loss=float(cases[840]['angle'])-float(cases[820]['angle'])-float(cases[840]['effective'])+float(cases[820]['effective'])
    print(arm,'last L/R',latest,'gap',empty,'resume L/R',first,'step 642 loss',round(loss,3))
