"""Express yaw impulse in instantaneous trunk heading coordinates and audit contact locations."""
from pathlib import Path
import numpy as np,sys,json,csv,io,hashlib
out=Path(__file__).resolve().parents[2]/'records/reports/rise-early-wrench'
meta=json.loads((out/'receipt.json').read_bytes())
with (out/'solves.csv').open() as f:records={(v['role'],int(v['world']),int(v['ms'])):v for v in csv.DictReader(f)}
with (out/'steps.csv').open() as f:controls={(v['role'],int(v['world']),int(v['n'])):v for v in csv.DictReader(f)}
def emit(name,table):
    buf=io.StringIO();wr=csv.DictWriter(buf,list(table[0]),lineterminator='\n')
    wr.writeheader()
    for row in table:wr.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
details=[];totals=[];positions=[]
for name,s in meta['records'].items():
    role=s['role'];world=s['world']
    path=out/name;assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['files'][name]
    with np.load(path) as z:d={k:z[k].astype(float) for k in z.files}
    local=[]
    for i in range(65):
        ms=(i-15)*4;rec=records[role,world,ms]
        a=d['contacts'][i,:int(d['count'][i])]
        heading=d['rot'][i].reshape(3,3)[:2,0]
        assert np.linalg.norm(heading)>.7
        x,y=heading/np.linalg.norm(heading)
        basis=np.array([[x,-y],[y,x]])
        for j,side in [(2,'left'),(3,'right')]:
            b=a[a[:,0]==j]
            p=(b[:,1:3]-d['com'][i,:2])@basis;f=b[:,4:6]@basis
            force=f.sum(axis=0);cop=np.average(p,weights=b[:,6],axis=0) if len(b) else [None,None]
            forward=-(p[:,1]*f[:,0]).sum();lateral=(p[:,0]*f[:,1]).sum()
            torque=forward+lateral+b[:,9].sum()
            assert abs(torque-float(rec[side+'_torque']))<2e-8
            for pt,fx,n in zip(p,f,b[:,6]):
                positions.append(dict(role=role,world=world,ms=ms,side=side,x=pt[0],y=pt[1],fx=fx[0],fy=fx[1],fz=n))
            row=dict(role=role,world=world,n=ms//20,ms=ms,side=side,count=len(b),
                cop_x_mm=cop[0]*1000 if len(b) else '',cop_y_mm=cop[1]*1000 if len(b) else '',
                forward_force=force[0],side_force=force[1],forward_moment=forward,lateral_moment=lateral,
                free=b[:,9].sum(),torque=torque)
            details.append(row);local.append(row)
    for side in ['left','right']:
        h=[r for r in local if r['side']==side and 0<=r['ms']<140]
        assert len(h)==35
        def impulse(key):return 4*sum(z[key] for z in h)
        t=[controls[role,world,n] for n in range(7)]
        assert abs(sum(float(z[side+'_impulse']) for z in t)-impulse('torque'))<1e-6
        totals.append(dict(role=role,world=world,side=side,contact_samples=sum(r['count']>0 for r in h),
             cop_x_mm=np.mean([z['cop_x_mm'] for z in h if z['count']]),
             cop_y_mm=np.mean([z['cop_y_mm'] for z in h if z['count']]),
             avg_forward_N=np.mean([z['forward_force'] for z in h]),avg_lateral_N=np.mean([z['side_force'] for z in h]),
             forward=impulse('forward_moment'),lateral=impulse('lateral_moment'),free=impulse('free'),total=impulse('torque'),
             peak_spin_error=max(float(z['spin_error']) for z in t),
             max_angle_error=max(float(z['max_joint_error']) for z in t)))
assert len(details)==1040 and len(totals)==16
for name,rows in [('axes',totals),('foot',details),('points',positions)]:emit(name,rows)
print('Verified',len(positions),'active sole contacts, 1040 foot samples and 16 integrated impulses')
