"""Replay the wait-length classifier only. Do not advance the plant or edit any decision."""
import csv,json,sys
from pathlib import Path
base=Path(__file__).resolve().parents[2]
cfg=json.loads((base/'configs/experiments/support_delay_margin.json').read_bytes())
out=base/'records/reports/support-delay-margin'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def emit(name,items):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
            w.writeheader();w.writerows(items)
    for a,b in zip(read(out/name),items,strict=True):
        for k,v in b.items():assert a[k]==str(v)
def rule(x):return 4 if x>=cfg['threshold_bw'] else 1
records=[];summary=[]
for i,stage in enumerate(cfg['sources']):
    folder=out.parent/stage
    samples=read(folder/'loads.csv');worlds=read(folder/('worlds.csv' if i else 'focus.csv'))
    for role in (['support-delay'] if i==0 else ['selected-first','selected-repeat']):
        by_id={int(x['world']):x for x in worlds if x['role']==role}
        inputs={}
        for x in samples:
            if x['role']==role:inputs.setdefault(int(x['world']),{})[int(x['k'])]=x
        found=0
        for w,p in sorted(inputs.items()):
            x=p[330]
            if not x['eligible']:continue
            start=int(x['eligible']);entry=x['entry']
            assert p[start]['ready']=='1'
            def minimum(end):
                return min(min(float(p[k][key]) for key in ['left_bw','right_bw']) for k in range(end-cfg['horizon']+1,end+1))
            current=minimum(start)
            previous=minimum(start-cfg['lag'])
            earliest=next((str(k) for k in sorted(p) if k>=start+rule(current) and p[k]['ready']=='1'),'')
            assert earliest==entry
            row=by_id[w]
            found+=1
            records.append(dict(role=role,world=w,first=start,entry=entry,elapsed=int(entry)-start if entry else '',
             minimum=round(current,9),margin=round(current-cfg['threshold_bw'],9),wait=rule(current),
             minus=rule(current+cfg['offsets'][0]),plus=rule(current+cfg['offsets'][1]),prior_min=round(previous,9),prior=rule(previous),
             stable=int(row['stable_frames'] if i else row['stable_controls']),roll=row['roll_entry'] if i else row['roll']))
        rr=[x for x in records if x['role']==role]
        summary.append(dict(role=role,paths=len(inputs),eligible=found,wait1=sum(r['wait']==1 for r in rr),wait4=sum(r['wait']==4 for r in rr),
           **{key:sum(r[key]!=r['wait'] for r in rr) for key in ['minus','plus','prior']}))
        print(*summary[-1].values())
emit('samples.csv',records);emit('summary.csv',summary)
print('Verified',len(records),'handoff clocks with load offsets and a one-sample delay')
# Give the first blocker on the handoff clock, using full precision measurements as recorded.
def evaluate(row):
    which=[]
    if int(row['head_contact']):which.append('head')
    if min(float(row['left_bw']),float(row['right_bw']))<.1:which.append('foot')
    if float(row['height_m'])<.11916:which.append('height')
    if float(row['observed_tilt'])>19:which.append('tilt')
    if float(row['observed_speed'])>1:which.append('rate')
    assert bool(which)==(row['ready']=='0')
    return ' '.join(which)
steps=[]
for x in records:
    if x['world'] not in [297,346,439,677]:continue
    source=cfg['sources'][int(x['role']!='support-delay')]
    for y in read(out.parent/source/'loads.csv'):
        if int(y['world'])!=x['world'] or y['role']!=x['role']:continue
        k=int(y['k']);d=k-x['first']
        if d<0 or (x['entry'] and k>int(x['entry'])):continue
        blocked=evaluate(y)
        if d<x['wait']:blocked=('wait '+blocked).strip()
        assert (blocked=='')==(y['active']=='1')
        steps.append(dict(role=x['role'],world=x['world'],k=k,offset=d,required=x['wait'],head=y['head_contact'],tilt=y['observed_tilt'],rate=y['observed_speed'],ready=y['ready'],active=y['active'],block=blocked))
emit('clock.csv',steps)
print('Verified',len(steps),'focus decision frames')
