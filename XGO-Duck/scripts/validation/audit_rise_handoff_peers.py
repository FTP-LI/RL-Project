"""Rebuild admission clocks from stored events and match successful supine traces before entry."""
from pathlib import Path
import csv,json,hashlib,io,sys
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-handoff-peers'
src=out.parent/'rise-knee-batch'
cfg=json.loads((root/'configs/experiments/rise_handoff_peers.json').read_bytes())
def check(p,digest):
    raw=p.read_bytes()
    if p.suffix=='.csv':
        # Preserve the original exporter format across Git checkout line endings.
        raw=raw.replace(b'\r\n',b'\n')
        if p.name=='loads.csv':raw=raw.replace(b'\n',b'\r\n')
    assert hashlib.sha256(raw).hexdigest()==digest,p
for f,h in cfg['sources'].items():check(src/f,h)
check(out/'events.json',cfg['events'])
events=json.loads((out/'events.json').read_bytes())
roles=cfg['roles']
def tab(p):
    with p.open() as f:return list(csv.DictReader(f))
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader()
    for row in rows:wr.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_text(encoding='utf8')==buf.getvalue(),name
def key(x):return x['role'],int(x['world'])
w={key(x):x for x in tab(src/'worlds.csv') if x['planned']=='1' and x['actual']=='supine'}
h={key(x):x for x in tab(src/'handoff.csv')}
u={(*key(x),int(x['k'])):x for x in tab(src/'loads.csv')}
motion={(*key(x),int(x['k'])):x for x in tab(src/'motion.csv')}
with np.load(src/'conditions.npz') as z:
    flags=z['flags']
    assert z['arms'].tolist()==roles
    assert z['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
assert len(w)==28
def row(r,i,k):return u[r,i,k]
def val(r,i,k,f):return float(row(r,i,k)[f])
def measure(r,i):
    return np.array([[val(r,i,k,f) for f in cfg['axes']] for k in range(330,335)])
def dist(r,i,s,j):
    return np.sqrt(np.mean(((measure(r,i)-measure(s,j))/cfg['scale'])**2))
def success(r,i):return int(w[r,i]['complete'])
def problems(x):
    return [name for name,c in [('head',int(x['head_contact'])),('foot',min(float(x['left_bw']),float(x['right_bw']))<.1),
            ('height',float(x['height_m'])<.11916),('tilt',float(x['observed_tilt'])>19),('speed',float(x['observed_speed'])>1)] if c]
def audit():
    overview=[];clocks=[];matches=[];within=[];frames=[];samples=[]
    for r,i in sorted(w):
        e=events[r][str(i)]
        assert e['anchor']=='right-mobile'
        # Second plateau jumps to clock 375. Eligibility requires clock >=400.
        skip=e['skip'];begin=skip['control']+25
        assert 1<=skip['skip']<=23 and 334<begin<380
        first=next(k for k in range(begin,431) if not problems(row(r,i,k)))
        assert first==int(h[r,i]['eligible'])==e['first']['k']
        effective=np.max(np.abs(np.array(e['first']['sent'])-e['first']['normal']))>1e-6
        assert int(effective)==int(h[r,i]['effective'])
        outside=all(val(r,i,k,'observed_tilt')>15 for k in range(first-2,first+1))
        low=min(val(r,i,k,x) for k in range(first-4,first+1) for x in ('left_bw','right_bw'))
        gate=r.startswith('phase') and outside and low<.40
        def phase_wait(k):return gate and k<first+10 and val(r,i,k,'phase')<36
        entry=next(k for k in range(first,431) if not problems(row(r,i,k)) and not phase_wait(k))
        assert e['entry']==[entry] and entry==int(h[r,i]['entry'])==int(w[r,i]['entry'])
        assert bool(effective)==bool(first!=entry)
        late=[]
        for k in range(330,entry+1):
            x=row(r,i,k);issues=problems(x)
            assert bool(issues)==(x['ready']=='0')
            wait=bool(k>=first and phase_wait(k))
            if k>=begin and k<entry:late.append((k,issues,wait))
            clocks.append(dict(role=r,world=i,step=k,clock=k+400-begin if k>=skip['control'] else '',clock_ok=int(k>=begin),
                  blocks='+'.join(issues),phase_wait=int(wait),ready=x['ready'],entered=int(k==entry),head_bw=float(x['head_bw']),
                  head=x['head_contact'],min_bw=min(float(x['left_bw']),float(x['right_bw'])),height=float(x['height_m']),
                  tilt=float(x['observed_tilt']),speed=float(x['observed_speed']),phase=float(x['phase'])))
        terminal=flags[roles.index(r),-150:,i]
        count=int((terminal==0).sum())
        assert count==sum(int(motion[r,i,k]['stable']) for k in range(401,551))
        overview.append(dict(role=r,world=i,skip_at=skip['control'],clock_open=begin,eligible=first,changed=first if effective else '',
            entry=entry,clock_to_first=first-begin,wait=entry-first,head_only=sum(a==['head'] and not b for k,a,b in late),
            head_any=sum('head' in a for k,a,b in late),phase_only=sum(not a and b for k,a,b in late),
            other=sum((a!=['head'] or b) and not(not a and b) for k,a,b in late),
            first_phase=val(r,i,first,'phase'),first_min5=low,outside3=int(outside),neck_hold=len(e['holds']),
            speed401=val(r,i,401,'body_speed'),yaw401=val(r,i,401,'body_z'),flags401=int(terminal[0]),stable=count,complete=success(r,i)))
        if i not in cfg['focus']:continue
        peers=sorted((dist(r,i,r,j),j) for s,j in w if s==r and j!=i and success(s,j))
        for rank,(d,j) in enumerate(peers,1):
            matches.append(dict(role=r,world=i,peer=j,rank=rank,distance=d,passed_all=int(all(success(s,j) for s in roles))))
        for s in roles:
            if s!=r:within.append(dict(role=r,world=i,other=s,distance=dist(r,i,s,i),other_success=success(s,i),
                first_delta=int(h[s,i]['eligible'])-first,entry_delta=int(h[s,i]['entry'])-entry))
        for kind,j in [('nearest',peers[0][1]),('consistent',next(j for d,j in peers if all(success(s,j) for s in roles)))]:
            for axis,offsets in [('step',range(330,411)),('entry',range(-12,69))]:
                for x in offsets:
                    t=x if axis=='step' else entry+x
                    v=x if axis=='step' else int(h[r,j]['entry'])+x
                    rec=dict(role=r,world=i,peer=j,ref=kind,axis=axis,offset=x,step=t,peer_step=v)
                    for col in cfg['axes']+['head_contact','body_speed','observed_speed','ready']:
                        rec[col]=val(r,i,t,col)-val(r,j,v,col)
                    frames.append(rec)
    for n,rows in [('overview',overview),('clocks',clocks),('matches',matches),('within',within),('aligned',frames)]:emit(n,rows)
    print('Rebuilt',len(overview),'handoffs and',len(frames),'paired frames')
if __name__=='__main__':audit()
