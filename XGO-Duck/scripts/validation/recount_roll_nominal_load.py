"""Verify the recorded boundary readback using the exported positions and contact counts."""
import csv
from pathlib import Path

folder=Path(__file__).resolve().parents[2]/'records/reports/roll-nominal-load'
def rows(name):
    with (folder/(name+'.csv')).open() as fp:
        return list(csv.DictReader(fp))
steps=rows('substeps')
clock=rows('clock')
assert len(steps)==1760 and len(clock)==22
for item in rows('scene'):
    case=[r for r in steps if r['arm']==item['arm'] and r['world']==item['world']]
    assert [int(r['ms']) for r in case]==list(range(401,621))
    assert int(item['weak_ms'])==sum(float(r['head_bw'])<=.01 for r in case)
    assert int(item['no_points_ms'])==sum(int(r['head_points'])==0 for r in case)
    assert all((int(r['next_points'])>0)==int(r['head_end']) for r in case if int(r['ms'])%20==0)
    assert item['missed']==' '.join(r['k'] for r in case if int(r['k'])>=623 and int(r['ms'])%20==0 and r['ground_end']=='0')
for a in rows('admission'):
    sample=[r for r in clock if r['arm']==a['arm']]
    n,last,after=[sum(int(r[k]) for r in sample) for k in ['total','last_vs_end','next_vs_end']]
    assert n==9856 and after==0
    assert sum(int(r['last_yes_end_no'])+int(r['last_no_end_yes']) for r in sample)==last
    assert sum(int(a[k]) for k in ['stand','forward','backward','turn-left','turn-right','strafe-left','strafe-right'])==int(a['ready'])
    print(a['arm'],'last / next differences',last,after,'of',n,'ready',a['ready'],'left',a['turn-left'])
