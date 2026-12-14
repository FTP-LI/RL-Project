"""Policy-time audit of reconstructed feedback, with direct and delayed 10 ms arrivals."""
from pathlib import Path
import csv,json,hashlib,math,sys
import numpy as np
from decode_stand_state_packet import velocities
base=Path(__file__).resolve().parents[2];out=base/'records/reports/stand-feedback-period'
cfg=json.loads((base/'configs/experiments/stand_feedback_period.json').read_bytes())
for src,h in cfg['inputs'].items():
    b=(base/src).read_bytes()
    assert hashlib.sha256(b if src.endswith('.npz') else b.replace(b'\r\n',b'\n')).hexdigest()==h,src
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def check(name,rows):
    f=out/name
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(rows)
    assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
source=out.parent/'stand-servo-resolution'
with np.load(out.parent/'stand-package-rise/observations.npz') as z:d=dict(z)
original=read(source/'frames.csv')
rules=json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())
unit=math.radians(rules['SERVO_SPEED_UNIT']*360/4096)
limit=rules['hold_speed']
pairs=list(zip(d['role'],map(int,d['world'])))
assert len(original)==164 and len(pairs)==20
# One slot between recorded samples. 'hold' and 'linear' are hypotheses, not telemetry.
def run(seq,period,mode,age,counts):
    if period==20:
        assert mode=='recorded' and age==0
        packets=seq
    else:
        packets=np.empty((len(seq)*2-1,14),float)
        packets[::2]=seq
        packets[1::2]=seq[:-1] if mode=='hold' else (seq[:-1]+seq[1:])*.5
    if counts:packets=np.rint(packets/unit)*unit
    filtered=[];old=None
    for sample in packets:
        old=velocities(old,sample,period*.001)
        filtered.append(old)
    stamps=np.arange(len(packets))*period
    j=np.searchsorted(stamps,np.arange(len(seq))*20-age,side='right')-1
    assert (stamps[j[1:]]==np.arange(1,len(seq))*20-age).all()
    # First slot has no preceding packet in the delayed fixture. It is outside the test.
    result=np.asarray(filtered)[np.maximum(0,j)]
    if age:result[0]=np.nan
    return result
runs=[];ticks=[];paths=[];interval=[]
for period,mode,age in [(20,'recorded',0),(10,'linear',0),(10,'hold',0),(10,'linear',10),(10,'hold',10)]:
    for quant in [False,True]:
        tag=dict(period_ms=period,middle=mode,age_ms=age,counts=int(quant))
        diff=0
        cases=[]
        for i,(role,w) in enumerate(pairs):
            observed=d['v'][i,:,6:].astype(float)
            series=run(observed,period,mode,age,quant)
            ref=[];found=[]
            for row in original:
                if (row['role'],int(row['world']))!=(role,w):continue
                k=int(row['k']);j=k-300
                load=int(row['loaded'])
                assert j>0 and bool(load)==(min(d['feet'][i,j])>=rules['hold_load'])
                speed=max(abs(series[j]))
                truth=max(abs(observed[j]))
                assert abs(truth-float(row['raw']))<1e-6 and np.isfinite(speed)
                if period==20:
                    assert abs(speed-float(row['counts_smooth' if quant else 'smooth']))<1e-6
                actual=bool(load and truth<=limit);test=bool(load and speed<=limit)
                if actual:ref.append(k)
                if test:found.append(k)
                if test!=actual:diff+=1
                ticks.append(dict(**tag,role=role,world=w,k=k,peak=round(float(speed),7),actual=int(actual),predicted=int(test)))
                if period==20 and quant:
                    digit=int(row['max_count'])
                    lo=max(0.,(digit-.5)*unit);hi=(digit+.5)*unit
                    assert lo<=truth<=hi
                    certain='inside' if hi<=limit else 'outside' if lo>limit else 'ambiguous'
                    interval.append(dict(role=role,world=w,k=k,loaded=load,max_count=digit,low=round(lo,7),high=round(hi,7),band=certain,truth=int(actual)))
            outcome=('extra' if found else 'silent') if not ref else ('unresolved' if not found else 'exact' if found[0]==ref[0] else 'early')
            cases.append(dict(**tag,role=role,world=w,k=ref[0] if ref else '',predicted=found[0] if found else '',outcome=outcome))
        paths.extend(cases)
        runs.append(dict(**tag,changed_frames=diff,**{key:sum(z['outcome']==key for z in cases) for key in ('exact','early','unresolved','extra','silent')}))
assert len(interval)==164 and len(ticks)==1640 and len(paths)==200
for f,r in [('summary.csv',runs),('paths.csv',paths),('ticks.csv',ticks),('bands.csv',interval)]:check(f,r)
amb=[r for r in interval if r['loaded'] and r['band']=='ambiguous']
print('Verified',len(paths),'path checks and',len(ticks),'decisions. Ambiguous loaded readings:',len(amb),'including',sum(x['truth'] for x in amb),'true events')
