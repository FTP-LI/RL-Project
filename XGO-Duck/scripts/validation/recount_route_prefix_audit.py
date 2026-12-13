"""Recount route transitions and matched speed errors with the Python standard library."""
import csv, sys
from pathlib import Path
from statistics import mean
from collections import Counter
out=Path(__file__).resolve().parents[2]/'records/reports/route-prefix-audit'
def rows(name):
    with (out/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def verify(name,records):
    if '--write' in sys.argv:
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,list(records[0]),lineterminator='\n')
            w.writeheader();w.writerows(records)
    assert rows(name)==[{k:str(v) for k,v in x.items()} for x in records]
def main():
    snapshots=rows('snapshots')
    assert len(snapshots)==4 and len({x['initial'] for x in snapshots})==1
    for f in ('snapshot','physical'):assert len({x[f] for x in snapshots})==4
    raw=rows('cases');assert len(raw)==3584
    scores=rows('seconds')
    v={(x['source'],x['role'],int(x['world'])):x for x in scores}
    assert len(v)==len(scores)
    results=[];timing=[];changes=[]
    for role,totals in [('selected-first',(865,880)),('selected-repeat',(876,877))]:
        a,b=[{int(x['world']):x for x in raw if x['source']==tag and x['role']==role} for tag in ('accepted','candidate')]
        assert set(a)==set(b)==set(range(896))
        assert all(a[i]['command']==b[i]['command'] and a[i]['requested']==b[i]['requested'] for i in a)
        for data,n in zip((a,b),totals):
            for w,x in data.items():
                assert (x['phase']=='admitted')==(x['command_ok']!='')
                assert (x['result']=='complete')==(x['command_ok']=='1' and x['rise']=='1')
            assert sum(x['result']=='complete' for x in data.values())==n
        for cmd in ('stand','forward','backward','turn-left','turn-right','strafe-left','strafe-right'):
            ids=sorted(i for i in a if a[i]['command']==cmd);assert len(ids)==128
            aa,bb=[{i for i in ids if data[i]['result']=='complete'} for data in (a,b)]
            common=[i for i in ids if a[i]['phase']==b[i]['phase']=='admitted']
            results.append(dict(role=role,command=cmd,accepted=len(aa),candidate=len(bb),both_complete=len(aa&bb),gained=len(bb-aa),lost=len(aa-bb),neither=len(set(ids)-aa-bb),common_entry=len(common)))
            for i in ids:
                if i not in aa&bb:
                    changes.append(dict(role=role,command=cmd,world=i,accepted=a[i]['result'],candidate=b[i]['result'],accepted_deg=round(float(a[i]['effective']),3),candidate_deg=round(float(b[i]['effective']),3)))
            if cmd not in ('forward','strafe-left','strafe-right'):continue
            for start,end in [(1,4),(5,5),(6,20),(1,20)]:
                entry=dict(role=role,command=cmd,start=start,end=end,n=len(common))
                for tag in ('accepted','candidate'):
                    data=[v[tag,role,i] for i in common]
                    target=.15 if cmd=='forward' else .08
                    assert all(float(x['target'])==target and x['command']==cmd for x in data)
                    entry[tag]=round(mean(abs(float(x[f's{j:02d}'])-target) for x in data for j in range(start,end+1)),8)
                timing.append(entry)
                if start==1 and end==20:print(role,cmd,len(common),entry['accepted'],entry['candidate'])
    verify('groups',results);verify('differences',changes);verify('tracking',timing)
    print('PASS | 3584 records | 4 distinct step-600 states | 14 groups')
if __name__=='__main__':main()
