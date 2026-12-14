"""Exercise the offline packet reader with recorded signals and isolated timestamp fixtures."""
from pathlib import Path
from dataclasses import replace
import sys,csv,json,hashlib,struct,math
import numpy as np
from decode_stand_state_packet import decode,audit,velocities,U32,MASK
base=Path(__file__).resolve().parents[2];out=base/'records/reports/stand-state-packet'
conf=json.loads((base/'configs/experiments/stand_state_packet.json').read_bytes())
for name,digest in conf['sources'].items():
    data=(base/name).read_bytes()
    assert hashlib.sha256(data if name.endswith('.npz') else data.replace(b'\r\n',b'\n')).hexdigest()==digest
source=json.loads((out.parent/'board-support-audit/source-map.json').read_bytes())
assert source['velocity_alpha']==.4 and source['reference_interval_s']==.01
assert conf['dt']==source['control_period_s']==.02
with np.load(out.parent/'stand-package-rise/observations.npz') as z:d=dict(z)
with (out.parent/'rise-second-wait/gates.csv').open() as f:
    wait={(r['role'],int(r['world']),int(r['step'])):r for r in csv.DictReader(f) if int(r['prior_clock'])<375 and int(r['offset'])<=0}
wire=struct.Struct(source['wire_format'])
assert wire.size==240
def encode(a):
    # Input indices come from the independent firmware and policy source audit.
    ordered=dict(zip(source['policy_ids'],np.degrees(a.astype(float))))
    return [ordered.get(i,0.) for i in source['motor_ids']]
paths=[];ticks=[];stats=[];err=np.zeros(3);n=0
for signal in ['truth','observation']:
    for i,w in enumerate(d['world']):
        role=d['role'][i]
        ref=[];observed={'raw':[],'filtered':[]}
        prev=None;host=None;old=None
        for j in range(131):
            k=300+j
            q=d['q'][i,j,7:]
            v=d['v'][i,j,6:] if signal=='truth' else d['sensed'][i,j,20:34]
            goal=d['plan'][i,j]
            # IMU payload and counters are fixtures. 'goal' here tests ordering only.
            us=(U32-60000+20000*j)&U32
            blob=wire.pack(b'DQS1',1,1,0x7fff,j,us,(us-1000)&U32,j,0,20000,0,0,0,0,0,0,16384,0,0,0,*encode(q),*encode(v),*encode(goal))
            row=decode(blob);n+=1
            assert (row.seq,row.sample_us,row.imu_us,row.command_seq)==(j,us,(us-1000)&U32,j)
            now=j*conf['dt']
            assert not audit(row,now,prev,host)
            filtered=velocities(old,row.velocities,conf['dt'] if host is None else now-host)
            numeric=np.asarray([row.angles,row.velocities,row.targets])
            err=np.maximum(err,abs(numeric-np.array([q,v,goal])).max(axis=1))
            # Compare to an independent vector calculation at the nominal interval.
            fvec=numeric[1] if j==0 else .16*fvec+.84*numeric[1]
            assert np.max(abs(fvec-filtered))<1e-11
            prev=row;host=now;old=filtered
            original=wait.get((role,w,k))
            if original is None:continue
            if int(original['ready']):ref.append(k)
            loaded=min(d['feet'][i,j])>=.10
            speeds=[max(map(abs,val)) for val in (row.velocities,filtered)]
            for name,speed in zip(observed,speeds):
                if loaded and speed<=.10:observed[name].append(k)
            ticks.append(dict(source=signal,role=role,world=w,k=k,raw=round(speeds[0],7),filtered=round(speeds[1],7),
                              loaded=int(loaded),ready=original['ready']))
        for method,steps in observed.items():
            result=('extra' if steps else 'silent') if not ref else ('unresolved' if not steps else 'early' if steps[0]<ref[0] else 'exact')
            paths.append(dict(source=signal,method=method,role=role,world=w,reference=ref[0] if ref else '',first=steps[0] if steps else '',outcome=result))
    for method in observed:
        cases=[z for z in paths if z['source']==signal and z['method']==method]
        stats.append(dict(source=signal,method=method,**{key:sum(z['outcome']==key for z in cases) for key in ('exact','early','unresolved','extra','silent')}))
assert len(ticks)==328 and n==5240 and len(paths)==80
assert max(err)<2e-6 and stats[0]['exact']==16
# Each fault differs from a valid pair in only the listed field.
a=replace(row,seq=U32,sample_us=U32-9000,imu_us=U32-10000)
b=replace(row,seq=0,sample_us=10999,imu_us=9999)
assert not audit(b,.02,a,0)
faults=[]
for field,bad,expected in [('mask',MASK-1,'servo_missing'),('seq',1,'sequence'),('seq',U32,'sequence'),
    ('imu_us',a.imu_us,'imu_us'),('imu_us',a.imu_us-1,'imu_us'),('flags',0,'imu_invalid'),
    ('sample_us',a.sample_us,'sample_us'),('sample_us',a.sample_us-1,'sample_us')]:
    actual=audit(replace(b,**{field:bad}),.02,a,0)
    assert actual==(expected,)
    faults.append(dict(field=field,value=bad,issue=actual[0]))
assert audit(b,0,a,0)==('host_order',)
assert not audit(replace(b,mask=MASK),.02,a,0)
assert velocities([1]*14,[0]*14,.101)==tuple([0]*14)
for raw in (blob[:-1],b'X'+blob[1:],blob[:-4]+struct.pack('<f',math.nan)):
    try:decode(raw)
    except ValueError:continue
    raise AssertionError('accepted malformed data')
for name,items in [('frames.csv',ticks),('paths.csv',paths),('summary.csv',stats),('faults.csv',faults)]:
    f=out/name
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(items)
    with f.open() as h:assert list(csv.DictReader(h))==[{k:str(v) for k,v in row.items()} for row in items]
print('Verified',n,'synthetic packets, 80 first-event checks, max errors',err)
