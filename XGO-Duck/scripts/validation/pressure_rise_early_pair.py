"""Separate pressure-centre motion from changes of tangential force, per solve."""
from pathlib import Path
import numpy as np,sys,json,csv,io,hashlib
out=Path(__file__).resolve().parents[2]/'records/reports/rise-early-pair'
meta=json.loads((out/'receipt.json').read_bytes())
def keyed(file):
    with (out/file).open() as f:return {(x['tag'],x['arm'],int(x['ms'])):x for x in csv.DictReader(f)}
solves=keyed('solves.csv');balance=keyed('balance.csv')
rows=[];windows=[]
for tag,snap in meta['snapshots'].items():
    p=out/(tag+'.npz');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(p) as z:d={k:z[k].astype(float) for k in z.files}
    for j,h in [(0,1),(3,2)]:
        a,b=[meta['order'][i] for i in [j,h]]
        accum=np.zeros(9)
        for i in range(50):
            def foot(t):
                pts=d['contacts'][t,i,:int(d['count'][t,i])]
                c=pts[pts[:,0]==2]
                x,y=d['rot'][t,i].reshape(3,3)[:2,0]
                rot=np.array([[x,-y],[y,x]])/np.hypot(x,y)
                point=(c[:,1:3]-d['com'][t,i,:2])@rot
                f=c[:,4:6]@rot
                cop=np.average(point,axis=0,weights=c[:,6]) if len(c) else np.zeros(2)
                forward=-point[:,1]@f[:,0];lateral=point[:,0]@f[:,1]
                tau=forward+lateral+c[:,9].sum()
                rec=solves[tag,meta['order'][t],i*4]
                assert abs(tau-float(rec['left']))<1e-8
                return np.array([*cop,*f.sum(0),c[:,6].sum(),len(c),tau,float(rec['right']),forward,lateral])
            orig=foot(j);alt=foot(h)
            # When one foot has no pressure centre, evaluate force at the other
            # branch's centre and assign zero displacement for this solve.
            if not orig[5]:orig[:2]=alt[:2]
            if not alt[5]:alt[:2]=orig[:2]
            x,y,u,v=(orig[:4]+alt[:4])/2
            dx,dy,du,dv=(alt-orig)[:4]
            dl,dr,longitudinal,transverse=(alt-orig)[6:]
            fwd=-y*du;side=x*dv;cx=dx*v;cy=-dy*u
            spread=dl-(fwd+side+cx+cy)
            accum+=4*np.array([dl,dr,longitudinal,transverse,fwd,side,cx,cy,spread])
            ms=(i+1)*4
            val=dict(tag=tag,rep=a[-1],ms=ms,left=accum[0],right=accum[1],both=sum(accum[:2]),
                forward=accum[2],lateral=accum[3],force_x=accum[4],force_y=accum[5],centre_x=accum[6],centre_y=accum[7],spread=accum[8])
            assert abs(sum(accum[4:])-accum[0])<1e-8
            rows.append(dict(**val,old_n=int(orig[5]),new_n=int(alt[5]),old_normal=orig[4],new_normal=alt[4],
                delta_fx=du,delta_fy=dv,delta_x_mm=1000*dx,delta_y_mm=1000*dy))
            if ms in (20,60,140,200):
                def change(key):return float(balance[tag,b,ms][key])-float(balance[tag,a,ms][key])
                windows.append(dict(**val,ground=change('ground'),whole=change('whole'),spin=change('spin')))
assert len(rows)==400 and len(windows)==32
for name,table in [('pressure',rows),('reversal',windows)]:
    buf=io.StringIO();wr=csv.DictWriter(buf,list(table[0]),lineterminator='\n');wr.writeheader()
    for row in table:wr.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    file=out/(name+'.csv')
    if '--write' in sys.argv:file.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert file.read_text(encoding='utf8')==buf.getvalue()
print('Verified 400 pairs of contacts and 32 cumulative windows')
