"""Isolate servo count spacing from reception filtering. No hardware reads or fitted parameters."""
from pathlib import Path
import csv,hashlib,json,math,sys
import numpy as np
from decode_stand_state_packet import velocities
base=Path(__file__).resolve().parents[2];out=base/'records/reports/stand-servo-resolution'
cfg=json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())
for f,h in cfg['sources'].items():
    raw=(base/f).read_bytes()
    assert hashlib.sha256(raw if f.endswith('.npz') else raw.replace(b'\r\n',b'\n')).hexdigest()==h
if '--source' in sys.argv:
    # Optional audit for the locally archived package, excluded from public Git.
    import zipfile,tarfile,io,re
    local=json.loads((base/'configs/experiments/board_support_audit.json').read_bytes())
    with (base/local['package']).open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==local['sha256']
    with zipfile.ZipFile(base/local['package']) as z:
        member,=[p for p in z.namelist() if p.endswith('.ard')]
        with tarfile.open(fileobj=io.BytesIO(z.read(member))) as t:
            for file,proof in cfg['firmware'].items():
                key,=[p for p in t.getnames() if p.endswith('/src/sketch/'+file)]
                buf=t.extractfile(key).read()
                assert hashlib.sha256(buf).hexdigest()==proof['sha256']
                rows=buf.decode().splitlines()
                if file=='duck_config.h':
                    for line,name in [(9,'M_N'),(10,'M_A'),(12,'SERVO_SPEED_UNIT')]:
                        assert name in rows[line-1] and float(rows[line-1].split('=')[1].split('f')[0])==cfg[name]
                else:
                    assert 'M_A / M_N' in rows[230] and 'SERVO_SPEED_UNIT * (360.0f / 4096.0f)' in rows[232]
with np.load(out.parent/'stand-package-rise/observations.npz') as z:d=dict(z)
with (out.parent/'rise-second-wait/gates.csv').open() as h:
    wait={(r['role'],int(r['world']),int(r['step'])):r for r in csv.DictReader(h) if int(r['prior_clock'])<375 and int(r['offset'])<=0}
step=math.radians(cfg['SERVO_SPEED_UNIT']*360/4096)
angle=math.radians(cfg['M_A']/cfg['M_N'])
assert step<.10<2*step
details=[];paths=[];stats=[]
for i,w in enumerate(d['world']):
    role=d['role'][i]
    vs=d['v'][i,:,6:].astype(float)
    pos=d['q'][i,:,7:].astype(float)
    counts=np.rint(vs/step)
    quantized=counts*step
    def ema(series):
        old=None;result=[]
        for row in series:
            old=velocities(old,row,cfg['dt']);result.append(old)
        return np.array(result)
    series={'raw':vs,'smooth':ema(vs),'counts':quantized,'counts_smooth':ema(quantized),
            'angle_diff':np.diff(np.rint(pos/angle),axis=0,prepend=0)*angle/cfg['dt']}
    first={name:[] for name in series}
    for j in range(1,len(vs)):
        ref=wait.get((role,w,300+j))
        if ref is None:continue
        loaded=d['feet'][i,j].min()>=.1
        values={key:float(abs(x[j]).max()) for key,x in series.items()}
        assert abs(values['raw']-float(ref['speed']))<1e-6
        for key,val in values.items():
            if loaded and val<=.10:first[key].append(300+j)
        assert int(loaded and values['raw']<=.10)==int(ref['ready'])
        details.append(dict(role=role,world=w,k=300+j,loaded=int(loaded),max_count=int(abs(counts[j]).max()),
            **{key:round(v,7) for key,v in values.items()}))
    true=first['raw']
    for key,x in first.items():
        result=('extra' if x else 'silent') if not true else ('unresolved' if not x else 'early' if x[0]<true[0] else 'exact')
        paths.append(dict(role=role,world=w,method=key,actual=true[0] if true else '',predicted=x[0] if x else '',
            lead_ms=(true[0]-x[0])*20 if true and x else '',outcome=result))
for name in series:
    cases=[z for z in paths if z['method']==name]
    errors=[z for z in details if z['loaded'] and (z['raw']<=.10)!=(z[name]<=.10)]
    assert all(abs(z[key]-.10)>1e-7 for z in details for key in series)
    stats.append(dict(method=name,different_frames=len(errors),**{key:sum(z['outcome']==key for z in cases) for key in ['exact','early','unresolved','extra','silent']}))
assert len(details)==164 and len(paths)==100
for name,items in [('frames.csv',details),('paths.csv',paths),('summary.csv',stats)]:
    path=out/name
    if '--write' in sys.argv:
        with path.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(items)
    with path.open() as h:assert list(csv.DictReader(h))==[{k:str(v) for k,v in row.items()} for row in items]
print('Verified 164 times and 100 first-event decisions. Velocity and angle increments',step,angle)
