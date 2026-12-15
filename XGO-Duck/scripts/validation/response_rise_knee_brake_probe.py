"""Recompute the end scores and time the response with full-precision paired traces."""
from pathlib import Path
import json,hashlib,csv,io,sys
import numpy as np
from force_rise_turn_wrench import solve,rotation
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-brake-probe'
def read(f):return json.loads(f.read_bytes())
def table(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
def emit(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for row in rows:w.writerow({n:round(float(x),7) if isinstance(x,(np.floating,float)) else x for n,x in row.items()})
    f=out/name
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert buf.getvalue().encode()==f.read_bytes()
def load(tag,meta):
    p=out/(tag+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(p) as z:return dict(z)
def compute(tag,z,meta):
    step=meta['snapshots'][tag]['clock']
    k=next(b['k'] for b in meta['starts'] if b['tag']==tag)
    pos=k-step
    assert z['q'].shape==(4,551-step,21)
    # v[3:6] is expressed in the body frame. Rotation into the world has no effect on its norm.
    truth=[];events=[];solved=[];totals=[]
    for h,role in enumerate(meta['order']):
        q=z['q'][h].astype(float);v=z['v'][h].astype(float)
        turn=np.einsum('nij,nj->ni',rotation(q[:,3:7]),v[:,3:6])
        speed=np.linalg.norm(turn,axis=1)
        np.testing.assert_allclose(speed,np.linalg.norm(v[:,3:6],axis=1),atol=1e-8)
        filt=np.arange(401,551)-step
        feet=z['feet'][h,filt].all(axis=1)
        ok=(rotation(q[filt,3:7])[:,2,2]>=np.cos(np.deg2rad(15)))&(speed[filt]<=1)&(np.abs(q[filt,2]-.139158)<=.02)&feet
        low,high=np.asarray(read(out.parent/'rise-load-timing/receipt.json')['limits']).T
        ok&=np.all((q[filt,7:]>=low-np.deg2rad(2))&(q[filt,7:]<=high+np.deg2rad(2)),axis=1)
        truth.append(ok)
        a=z['sub'][h]
        wrench=solve(dict(q=a[:,:21],contacts=z['contacts'][h],count=z['count'][h],
            constraint=z['constraint'][h],com=z['com'][h],normal=z['load_newton'][h]))
        solved.append(wrench)
        for j in range(pos,len(q)):
            events.append(dict(tag=tag,arm=role,k=step+j,relative=j-pos,wx=turn[j,0],wy=turn[j,1],
              wz=turn[j,2],speed=speed[j],height=q[j,2],angle=q[j,19],rate=v[j,18]))
        totals.append(dict(tag=tag,arm=role,first_score_speed=speed[filt[0]],
            wx401=turn[filt[0],0],wy401=turn[filt[0],1],wz401=turn[filt[0],2],
            max_speed=max(speed[filt]),first_score_tilt=np.rad2deg(np.arccos(np.clip(rotation(q[filt,3:7])[0,2,2],-1,1))),
            valid=int(ok.sum()),invalid=' '.join(str(401+j) for j in np.where(~ok)[0])))
    pairs=[]
    for a,b in [(0,1),(3,2)]:
        # Control action applies before the five 4ms solves. Kinematics at k are still pre-command.
        def delta(key):return z[key][b].astype(float)-z[key][a].astype(float)
        u=delta('received')
        n=meta['arms'][tag+'-'+meta['order'][b]]
        assert (abs(u[pos,12])>2e-5)==n['applied'] and np.all(u[pos,:12]==0)
        assert not np.any(delta('v')[:pos+1])
        moments={}
        for foot in ('right','left','total'):
            x=(solved[b][foot+'_Nm']-solved[a][foot+'_Nm'])*1000
            moments[foot+'_after_3_mNm']=x[15:20].mean()
            moments[foot+'_first_80ms_mNms']=.004*x[:20].sum()
        pairs.append(dict(tag=tag,pair=meta['order'][a][-1],fork=k,triggered=int(n['applied']),delta_mrad=1000*u[pos,12],
           knee_next_rate=delta('v')[pos+1,18],knee_next_mrad=1000*delta('q')[pos+1,19],**moments,
           delta_speed401=totals[b]['first_score_speed']-totals[a]['first_score_speed'],
           original=int(truth[a].sum()),alternate=int(truth[b].sum())))
    return pairs,totals,events,truth

if __name__=='__main__':
    meta=read(out/'receipt.json')
    scored={(r['tag'],r['arm'],int(r['k'])):bool(int(r['good'])) for r in table('motion.csv') if int(r['k'])>=401}
    assert len(scored)==1200
    pairs=[];details=[]
    for tag in meta['snapshots']:
        p,t,ev,mask=compute(tag,load(tag,meta),meta);pairs.extend(p);details.extend(t)
        for j,role in enumerate(meta['order']):
            np.testing.assert_array_equal(mask[j],[scored[tag,role,k] for k in range(401,551)])
    emit('differences.csv',pairs);emit('window.csv',details)
    print('Checked 4 matched pairs, 8 angular-speed maxima and 1200 pose and contact labels')
