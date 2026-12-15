"""Compare fore-aft trunk recovery at the same age after the first standing command."""
from pathlib import Path
import json,hashlib,io,csv,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-patch-pair'
traces=[];totals=[]
for trial,src in [('hip',out.parent/'rise-early-pair'),('ankle',out)]:
    meta=json.loads((src/'receipt.json').read_bytes())
    with (src/'summary.csv').open() as f:scores={(v['tag'],v['arm']):v for v in csv.DictReader(f)}
    for tag,snap in meta['snapshots'].items():
        file=src/(tag+'.npz')
        assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['traces'][tag]
        with np.load(file) as z:
            for j,arm in enumerate(meta['order']):
                end=401-snap['first'];age=snap['original']
                assert end>=40
                q=z['q'][j,:end-age+1].astype(float)
                v=z['v'][j,:len(q)].astype(float)
                w,x,y,b=(q[:,3:7]/np.linalg.norm(q[:,3:7],axis=1)[:,None]).T
                # Elevation of trunk +X over the horizontal plane. Positive means nose up.
                up=np.stack([2*(x*b-w*y),2*(y*b+w*x),1-2*(x*x+y*y)],1)
                angle=np.rad2deg(np.arcsin(up[:,0]))
                slope=np.rad2deg(np.cross(up,v[:,3:6])[:,0]/np.sqrt(1-up[:,0]**2))
                tilt=np.rad2deg(np.arccos(up[:,2]))
                label=dict(tag=tag,test=trial,arm=arm)
                for i in range(len(q)):
                    traces.append(dict(**label,age=i+age,k=snap['clock']+i,elevation=angle[i],slope=slope[i],
                         tilt=tilt[i],left_bw=z['loads'][j,i,1],right_bw=z['loads'][j,i,2]))
                a=angle[25-age:]
                totals.append(dict(**label,entry=snap['first'],best_age=25+int(a.argmax()),best=max(a),
                     **{'angle'+str(age1):angle[age1-age] for age1 in (20,25,30,35,40)},
                     delta=angle[35-age]-angle[30-age],at401=angle[-1],tilt401=tilt[-1],
                     stable=int(scores[tag,arm]['stable'])))
assert len(totals)==32
for name,rows in [('elevation',traces),('recovery',totals)]:
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for row in rows:w.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
for tag in ['439','677','223','465']:
    subset=[r for r in totals if r['tag']==tag]
    print(tag,'age 30 to 35 change, 8 trajectories',np.round([x['delta'] for x in subset],2))
