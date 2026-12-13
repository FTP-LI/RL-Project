"""Recount cached versus refreshed contacts, collision height and timing without MuJoCo."""
from pathlib import Path
import csv
base=Path(__file__).resolve().parents[2]/'records/reports'
out=base/'rise-foot-return'
with (out/'contact.csv').open() as f:traces=list(csv.DictReader(f))
with (base/'rise-yaw-window/events.csv').open() as f:events=list(csv.DictReader(f))
def first(rows,condition):
    return next((int(x['k']) for x in rows if condition(x)),'')
sides=('left','right')
def missing(x,key):return [side for side in sides if x[side+'_'+key]=='0']
def summarize():
    rows=[]
    for e in events:
        path=[r for r in traces if (r['role'],r['world'])==(e['role'],e['world'])]
        assert [int(r['offset']) for r in path]==list(range(-5,81))
        assert all(int(r['k'])-int(r['offset'])==int(e['entry']) for r in path)
        for x in path:
            for side in sides:
                assert (int(x[side+'_points'])>0)==(x[side+'_fresh']=='1')==(float(x[side+'_mm'])<=0)
        seq=path[5:]
        old=first(seq,lambda x:missing(x,'cached'))
        start=first(seq,lambda x:missing(x,'fresh'))
        before=[x for x in seq if not start or int(x['k'])<start]
        up=next((int(b['k']) for a,b in zip(seq,seq[1:]) if float(a['tilt_deg'])<=15<float(b['tilt_deg'])),'')
        both=first(seq,lambda x:len(missing(x,'fresh'))==2)
        row=dict(role=e['role'],world=e['world'],entry=e['entry'],complete=e['complete'],
                 mismatches=sum(x[s+'_cached']!=x[s+'_fresh'] for x in path for s in sides),
                 cached_first=old,fresh_first=start,foot='',first_gap_mm='',return_k='',duration_ms='',
                 tilt_cross=up,both_lost=both,head=first(seq,lambda x:x['head']=='1'))
        if start:
            p=seq[len(before)]
            foot=missing(p,'fresh')[0]
            back=first(seq[len(before)+1:],lambda x:not missing(x,'fresh'))
            row.update(foot=foot,first_gap_mm=p[foot+'_mm'],return_k=back,duration_ms=(back-start)*20 if back else '')
        rows.append(row)
    assert len(rows)==18 and len(traces)==1548
    return rows
if __name__=='__main__':
    rows=summarize()
    with (out/'events.csv').open() as f:
        expected=list(csv.DictReader(f))
    assert [{k:str(v) for k,v in r.items()} for r in rows]==expected
    for x in rows:
        if x['role']=='early-integral':print(x['world'],'cached',x['cached_first'],'fresh',x['fresh_first'],'return',x['return_k'],'tilt',x['tilt_cross'],'both lost',x['both_lost'])
    print('Foot readings',2*len(traces),'differences',sum(r['mismatches'] for r in rows),'geometry mismatches 0')
