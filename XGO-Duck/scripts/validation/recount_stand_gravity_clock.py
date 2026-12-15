"""Recount the pre-action handoff gate, stopping at the first different switch."""
from pathlib import Path
import hashlib,json,csv,sys,io
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/stand-gravity-clock'
src=out.parent/'rise-wait-floor'
cfg=json.loads((root/'configs/experiments/stand_gravity_clock.json').read_bytes())
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
def read(f):
    with f.open(encoding='utf8') as fp:return list(csv.DictReader(fp))
def sha(f):return hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
for f,digest in cfg['public'].items():assert sha(root/f)==digest,f
ref=read(src/'decisions.csv')
signals={(r['role'],int(r['world']),int(r['k'])):r for r in read(src/'loads.csv')}
old={(r['role'],int(r['world'])):r for r in read(out.parent/'stand-imu-shift/entry.csv') if r['mode']=='gravity'}
if '--export' in sys.argv:
    local=root/'records/evaluations/rise-wait-floor'
    ledger=local/'collection.json';assert hashlib.sha256(ledger.read_bytes()).hexdigest()==cfg['ledger']
    records=json.loads(ledger.read_bytes())['branches']
    events={}
    for role,b in records.items():
        f=local/role/'pivot-journal/dwell-events.json'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==b['dwell-events.json']
        events[role]=json.loads(f.read_bytes())
    rows=[]
    for r in ref:
        a=events[r['role']][r['world']]
        skips=[z for z in a if z['skip']]
        assert len(skips)==1 and [z['control'] for z in a if z['entry']]==[int(r['entry'])]
        rows.append(dict(role=r['role'],world=r['world'],skip_tick=skips[0]['control'],advance=skips[0]['skip'],source=records[r['role']]['dwell-events.json']))
    emit('clock',rows)
clocks={(r['role'],int(r['world'])):r for r in read(out/'clock.csv')}
rows=[];timeline=[]
assert len(old)==len(ref)==len(clocks)==48
for r in ref:
    role=r['role'];world=int(r['world']);key=role,world
    clock=clocks[key]
    assert 352<=375-int(clock['advance'])<375
    opened=int(clock['skip_tick'])+400-375
    end=int(r['entry'])
    assert opened<=end
    def signal(k):return signals[role,world,k]
    def inclination(k):return float(signal(k)['observed_tilt'])
    def run(lag):
        first=None;wait=None;decisions=[]
        for k in range(opened,end+1):
            p=signal(k)
            angle=inclination(k-lag)
            allowed=(int(p['head_contact'])==0 and min(float(p['left_bw']),float(p['right_bw']))>=.1
                     and float(p['height_m'])>=.11916 and float(p['observed_speed'])<=1. and angle<=19)
            if not lag:assert int(allowed)==int(p['ready'])
            if allowed and first is None:
                first=k
                balance=min(float(signal(t)[col]) for t in range(k-4,k+1) for col in ['left_bw','right_bw'])
                outside=all(inclination(t-lag)>15 for t in range(k-2,k+1))
                defer=role.startswith('support-') or (role.startswith('floor-') and outside)
                wait=(4 if balance>=.40 else 1) if defer else 0
            switch=allowed and k>=first+wait
            decisions.append(dict(k=k,ready=int(allowed),switch=int(switch),tilt=angle,first=first,delay=wait))
            if switch:return first,wait,k,decisions
        return first,wait,None,decisions
    first,wait,entry,base=run(0)
    assert (first,wait,entry)==(int(r['first']),int(r['delay']),end),(key,first,wait,entry,r)
    fresh,delay,moved,late=run(1)
    assert abs(inclination(end-1)-float(old[key]['tilt']))<.001
    status='earlier' if moved and moved<end else ('same' if moved==end else 'pending')
    divergence=next((a['k'] for a,b in zip(base,late) if a['ready']!=b['ready'] or a['delay']!=b['delay']),None)
    for a,b in zip(base,late):
        timeline.append(dict(role=role,world=world,k=a['k'],tilt=a['tilt'],late_tilt=b['tilt'],ready=a['ready'],late_ready=b['ready'],
                delay=a['delay'],late_delay=b['delay'],switch=a['switch'],late_switch=b['switch']))
    rows.append(dict(role=role,world=world,opens=opened,first=first,late_first=fresh,wait=wait,late_wait=delay,
                     entry=end,late_entry=moved,old_veto=1-int(old[key]['still_allowed']),status=status,
                     first_rule_change=divergence,first_switch_change=min(end,moved or end) if moved!=end else None))
emit('summary',rows);emit('timeline',timeline)
print('Verified',len(rows),'original entries,',len(timeline),'aligned decisions',
      {key:sum(1 for v in rows if v['status']==key) for key in ('earlier','same','pending')})
