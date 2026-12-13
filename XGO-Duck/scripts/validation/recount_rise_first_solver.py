"""Audit every public figure, the one-to-one force matching and the zero boundary."""
import csv,math
from pathlib import Path
folder=Path(__file__).resolve().parents[2]/'records/reports/rise-first-solver'
def read(name):
    with (folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
fields=read('counters');detail=read('worlds')
assert len(fields)==156 and len(detail)==1248
for row in fields:
    d=[x for x in detail if (x['tag'],x['field'])==(row['tag'],row['field'])]
    assert len(d)==len(set(x['world'] for x in d))==8
    for x in d:
        assert abs(float(x['first'])-float(x['repeat']))==float(x['delta'])<=float(row['maximum'])
    if row['tag'] in ('restore','pre1'):assert float(row['maximum'])==0
    assert 0<=int(row['above_2e_5'])<=int(row['any'])<=896
    if row['field']=='body_rotation' and row['tag'].startswith('post'):
        print(row['tag'],'angular velocity differences above 0.00002 rad/s',row['above_2e_5'])
pairs=read('alignment');matches=read('rows')
assert len(pairs)==8
for x in pairs:
    assert x['same_contact_geometry']==x['same_input_multiset']=='1' and x['duplicate_keys']=='0'
    g=[r for r in matches if r['world']==x['world']]
    for key in ('first_row','repeat_row'):assert sorted(int(r[key]) for r in g)==list(range(int(x['rows'])))
    assert sum(r['first_row']!=r['repeat_row'] for r in g)==int(x['moved'])
    assert all(abs(float(r['first'])-float(r['repeat']))==float(r['delta']) for r in g)
    assert max(float(r['delta']) for r in g)==float(x['force_max'])>0
    print(x['world'],'moved',x['moved'],'of',x['rows'])
print('Verified matched constraint rows',len(matches))
