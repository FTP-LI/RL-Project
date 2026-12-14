"""Replay admission decisions on saved sensor packets. The contact bit is independent of load."""
from pathlib import Path
import numpy as np,json,csv,hashlib,sys
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-count-onset'
src=out.parent/'stand-velocity-counts'
cfg=json.loads((base/'configs/experiments/rise_count_onset.json').read_bytes())
for name,h in cfg['inputs'].items():
    b=(base/name).read_bytes()
    assert hashlib.sha256(b if name.endswith('.npz') else b.replace(b'\r\n',b'\n')).hexdigest()==h,name
def rows(f):
    with f.open() as fh:return list(csv.DictReader(fh))
def check(file,items):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as fh:
            wr=csv.DictWriter(fh,fieldnames=list(items[0]),lineterminator='\n');wr.writeheader();wr.writerows(items)
    assert rows(out/file)==[{k:str(v) for k,v in r.items()} for r in items]
def rnd(v):return round(float(v),7)
with np.load(out/'onset.npz') as z:a=dict(z)
with np.load(src/'handoff-traces.npz') as z:b=dict(z)
for key in ('roles','worlds'):np.testing.assert_array_equal(a[key],b[key])
roles=a['roles'].tolist();ids=a['worlds'].tolist()
log={(r['role'],int(r['world'])):r for r in rows(src/'handoff.csv')}
allg=[];times=[];gate=cfg['entry_gate']
for i,role in enumerate(roles):
    for j,w in enumerate(ids):
        entry=None;late=None;free=0
        for n in range(90):
            k=n+341;clock=k+int(a['offsets'][j])
            head=bool(a['heads'][i,n,j])
            force,left,right=b['bw'][i,n,j]
            height=b['q'][i,n,j,2]
            x=b['sensors'][i,n,j];norm=np.linalg.norm(x[3:6])
            speed=np.linalg.norm(x[:3])
            tilt=np.degrees(np.arccos(np.clip(-x[5]/norm,-1,1)))
            ready=dict(clock=clock>=400,head=not head,feet=min(left,right)>=gate['min_foot_bw'],height=height>=gate['min_height_m'],
                tilt=norm>0 and -x[5]>=norm*np.cos(np.deg2rad(gate['tilt_deg'])),speed=speed<=gate['speed_rad_s'])
            if clock>=400 and not head:free+=1
            else:free=0
            if all(ready.values()):
                if entry is None:entry=k
                if late is None and free>=3:late=k
            allg.append(dict(role=role,world=w,k=k,clock=clock,head=int(head),head_bw=rnd(force),left=rnd(left),right=rnd(right),
                height_mm=rnd(height*1000),tilt=rnd(tilt),speed=rnd(speed),free=free,failed='|'.join(t for t,v in ready.items() if not v)))
        assert str(entry or '')==log[role,w]['entry'],(role,w,entry,log[role,w])
        times.append(dict(role=role,world=w,advance=a['offsets'][j],eligible=400-a['offsets'][j],entry=entry or '',three_on_record=late or ''))
check('entry.csv',times);check('gates.csv',allg)
# Each post value is stamped at the end of the 4 ms interval, the target at its start.
items=[];contrast=[];j=ids.index(297)
for f in ('post_qpos','post_qvel','qfrc_actuator','qfrc_constraint','post_bw','target'):assert np.isfinite(a[f]).all()
for n,w in enumerate([297,439,677]):
    idx=ids.index(w)
    np.testing.assert_array_equal(a['post_qpos'][:,4::5,n],b['q'][:,1:26,idx])
    np.testing.assert_array_equal(a['post_qvel'][:,4::5,n],b['v'][:,1:26,idx])
    np.testing.assert_array_equal(a['target'][:,:,n],b['u'][:,:25,idx].repeat(5,axis=1))
for ms in range(4,281,4):
    pos=34+ms//4;k=341+pos//5
    target=a['target'][:,pos,0].astype(float)
    velocity=a['post_qvel'][:,pos,0].astype(float)
    torque=a['qfrc_actuator'][:,pos,0,6:].astype(float)
    load=a['post_bw'][:,pos,0,1:].astype(float)
    for i,role in enumerate(roles):
        head,left,right=load[i]
        row=dict(role=role,control=k,ms=ms,head=rnd(head),left=rnd(left),right=rnd(right),speed=rnd(np.linalg.norm(velocity[i,3:6])))
        for ix in (3,4,9,11,12):
            name=str(a['names'][ix])
            for col,field in [('target',target),('torque',torque),('rate',velocity[:,6:]),('angle',a['post_qpos'][:,pos,0,7:])]:
                row[name+'_'+col]=rnd(field[i,ix])
        items.append(row)
    row=dict(control=k,ms=ms)
    for tag,field in [('goal',target),('torque',torque),('rate',velocity[:,6:]),('feet',load[:,1:]),('body',velocity[:,3:6])]:
        diff=np.array([field[0]-field[1],field[0]-field[2],field[1]-field[2]])
        if tag=='body':delta=np.linalg.norm(diff,axis=1)
        else:
            ix=int(np.argmax(np.minimum(abs(diff[1]),abs(diff[2]))))
            row[tag+'_joint']=str(a['names'][ix]) if tag!='feet' else ['left','right'][ix]
            delta=abs(diff[:,ix])
        for name,val in zip(['ab','ac','bc'],delta):row[tag+'_'+name]=rnd(val)
    contrast.append(row)
check('ticks.csv',items);check('distances.csv',contrast)
print('Verified',len(times),'paths',len(allg),'gate packets',len(items),'aligned 297 samples and',len(contrast),'contrasts')
