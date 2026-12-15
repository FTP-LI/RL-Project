"""Look back strictly from a decision. Never substitute a previous force for the current contact sensor."""
from pathlib import Path
import numpy as np, json,csv,hashlib,io,sys
from itertools import groupby
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-unload-duration'
src=out.parent/'rise-replay-momentum'
old=out.parent/'rise-knee-feedback'
def checked(path,h):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h,path
    return path
def meta(path,h):return json.loads(checked(path,h).read_bytes())
cfg=json.loads((base/'configs/experiments/rise_unload_duration.json').read_bytes())
home=meta(base/'configs/experiments/rise_knee_feedback.json',cfg['home'])
def table(name,seq):
    b=io.StringIO();w=csv.DictWriter(b,list(seq[0]),lineterminator='\n');w.writeheader()
    for a in seq:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in a.items()})
    path=out/(name+'.csv')
    if '--write' in sys.argv:path.write_bytes(b.getvalue().encode())
    assert path.read_text(encoding='utf8')==b.getvalue(),path
def measure(load):
    assert len(load)==15 and np.all(load>=0)
    text=''.join('1' if x else '0' for x in load)
    runs=[len(list(group)) for key,group in groupby(text) if key=='0']
    assert sum(runs)==np.sum(load==0)
    return dict(force_bits='b'+text,total=4*sum(runs),longest=4*max(runs,default=0),
                trailing=4*(len(text)-len(text.rstrip('0'))))
def scan(ticks,data,k):
    ix=(ticks>=k-3)&(ticks<k)
    if ix.sum()!=15:return dict.fromkeys(['force_bits','total','longest','trailing'],'')
    np.testing.assert_array_equal(ticks[ix],np.arange(k-3,k).repeat(5))
    return measure(data[ix])
spans=[];pairs=[];detail=[];entries=[]
for mode,file,prefix in [('fixed','receipt.json',''),('motor','motor.json','motor-')]:
    ref=meta(src/file,cfg[mode])
    for tag,h in ref['traces'].items():
        with np.load(checked(src/(prefix+tag+'.npz'),h)) as d:
            samples=[]
            for j in range(16):
                arm=f"{tag}-{1+j//4}-{1+j%4}-"+['abba','baab'][j//4%2][j%4]
                assert arm in ref['arms']
                u=scan(d['ticks'][j],d['load_newton'][j,:,1],353)
                assert u['total']!=''
                rec=dict(tag=tag,mode=mode,arm=arm,**u)
                samples.append(rec);spans.append(rec)
            for j in range(0,16,4):
                for x,y in [(0,3),(1,2),(0,1),(3,2)]:
                    a,b=samples[j+x],samples[j+y]
                    pairs.append(dict(tag=tag,mode=mode,one=a['arm'],two=b['arm'],kind='same' if x+y==3 else 'different',
                            **{k:b[k]-a[k] for k in ['total','longest','trailing']}))
m=meta(old/'receipt.json',cfg['feedback'])
with (old/'scores.csv').open() as fp:scores={(r['tag'],r['arm']):r for r in csv.DictReader(fp)}
for tag,h in m['traces'].items():
    start=m['snapshots'][tag]['clock']
    z=dict(np.load(checked(old/(tag+'.npz'),h)))
    early=min(m['arms'][tag+'-'+a]['entry'] for a in m['order'][1:3])
    for j,arm in enumerate(m['order']):
        ref=m['arms'][tag+'-'+arm]
        score=scores[tag,arm];entry=ref['entry']
        assert int(score['entry'])==entry
        ticks=z['ticks'][j];f=z['sub'][j,:,47]
        assert (f>=0).all() and (np.diff(ticks)>=0).all()
        approved=None
        for k in range(start,max(357,entry+1)):
            p=k-start;o=z['obs'][j,p].astype(float);load=z['loads'][j,p]
            phase=np.rad2deg(abs(o[[9,18]]+np.array(home['home'],np.float32)[[3,12]]).mean())
            angle=np.degrees(np.arccos(np.clip(-o[5]/np.linalg.norm(o[3:6]),-1,1)))
            gyro=np.linalg.norm(o[:3])
            flags=dict(head=bool(z['head'][j,p]),load=load[1:].min()<.10,height=z['q'][j,p,2]<.11916,
                       angle=angle>19,gyro=gyro>1,knee=ref['applied'] and phase<home['degrees'] and p<home['max_wait'])
            blocks=','.join(key for key,b in flags.items() if b)
            if not blocks and approved is None:approved=k
            if k<352 and k not in (early,entry):continue
            ix=f[ticks==k-1];assert len(ix) in (0,5)
            role='wait' if k<entry else 'enter' if k==entry else 'after'
            record=dict(tag=tag,arm=arm,k=k,role=role,entry=entry,stable=int(score['stable']),
                head=int(flags['head']),head_bw=load[0],prior_bw=ix[-1] if len(ix) else '',
                angle=angle,gyro=gyro,knee=phase,blocks=blocks if role!='after' else '',**scan(ticks,f,k))
            detail.append(record)
            if k==entry:
                a=f[(ticks>=start)&(ticks<entry)]
                assert len(a)==(entry-start)*5
                b=f[ticks==entry];assert len(b)==5
                entries.append(dict(**record,before_ms=(int(np.where(a>0)[0][-1])-len(a))*4 if np.any(a>0) else '',
                   after_ms=int(np.where(b>0)[0][0])*4 if np.any(b>0) else '',first20=4*int(np.sum(b==0))))
        assert approved==entry
assert len(entries)==16 and len(spans)==len(pairs)==96
for name,rows in [('durations',spans),('pairs',pairs),('decisions',detail),('entries',entries)]:table(name,rows)
print('Verified 96 replay windows, 96 pairs, 16 first admissions and',len(detail),'decision records')
