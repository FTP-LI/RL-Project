"""Check alignment, angular momentum and the original contact wrench about the robot COM."""
from pathlib import Path
import numpy as np,csv,sys,json
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-turn-at-428'
cfg=json.loads((root/'configs/experiments/rise_turn_at_428.json').read_bytes())
src=out.parent/cfg['source']
with np.load(out/'turn.npz') as z:
    A,R,H,C=[z[k] for k in ('mat','rotation','total','com')]
    q,v,u,bw,act,frc=[z[k].astype(float) for k in ('q','v','u','bw','act','constraint')]
    names=z['names'].tolist()
roles=cfg['roles'];ids=cfg['worlds']
with np.load(src/'handoff-traces.npz') as z:
    assert z['roles'].tolist()==roles
    sel=[z['worlds'].tolist().index(i) for i in ids]
    for key,x in [('v',v),('q',q),('u',u)]:
        np.testing.assert_array_equal(z[key][:,:x[:,:,::5].shape[2],sel].transpose(0,2,1,3),x[:,:,::5])
with np.load(src/'intervals.npz') as z:
    np.testing.assert_array_equal(bw[:,:,:,1:],z['bw'][:,:,sel].transpose(0,2,1,3))
    np.testing.assert_array_equal(v[:,:,1:,3:6],z['v'][:,:,sel].transpose(0,2,1,3))
assert q.shape==(3,3,441,21)
mul=lambda a,b:np.einsum('...ij,...j->...i',a,b)
vec=v.reshape(-1,20)
np.testing.assert_allclose(mul(A,vec),H,atol=1e-9)
I=A[:,:,3:6]@R.transpose(0,2,1)
np.testing.assert_allclose(I,I.transpose(0,2,1),atol=1e-9)
assert np.linalg.eigvalsh(I).min()>0
G=np.linalg.inv(I)
equiv=mul(G,H)[:,2].reshape(3,3,441)
joint=(-(G@A[:,:,6:])[:,2,:]*vec[:,6:]).reshape(3,3,441,14)
omega=mul(R,vec[:,3:6])[:,2].reshape(3,3,441)
np.testing.assert_allclose(equiv+joint.sum(-1),omega,atol=1e-8)
# MuJoCo free joint translation in world coordinates; rotational DOFs in body frame.
atroot=mul(R.reshape(3,3,441,3,3)[:,:,:-1],frc[:,:,:,3:6])
lever=q[:,:,:-1,:3]-C.reshape(3,3,441,3)[:,:,:-1]
torque=atroot[...,2]+np.cross(lever,frc[...,:3])[...,2]
hz=H[:,2].reshape(3,3,441)
impulse=cfg['dt']*torque
err=np.diff(hz,axis=-1)-impulse
speed=np.linalg.norm(v[...,3:6],axis=-1)
def check(file,rows):
    path=out/file
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    with path.open() as f:old=list(csv.DictReader(f))
    assert len(rows)==len(old)
    for r,a in zip(rows,old):
        for key,value in r.items():
            if isinstance(value,str):assert value==a[key]
            else:assert abs(value-float(a[key]))<1e-7
def when(series,limit):
    hits=np.flatnonzero(series>=limit)
    return int(hits[0]) if len(hits) else None
onsets=[];marks=[];snap=[]
for j,w in enumerate(ids):
    for other in [1,2]:
        loads=abs(bw[0,j,:,1:]-bw[other,j,:,1:])
        rate=np.linalg.norm(v[0,j,:,3:6]-v[other,j,:,3:6],axis=-1)
        commands=abs(u[0,j]-u[other,j])
        for typ,values,threshold,offset,labels in [
            ('load',loads,'load_bw',1,['head','left','right']),
            ('body_rate',rate[:,None],'rate_rad_s',0,['norm']),
            ('command',commands,'command_rad',0,names)]:
            ix=when(values.max(1),cfg['thresholds'][threshold])
            if ix is None:continue
            n=ix+offset
            onsets.append(dict(world=w,compare=roles[other],signal=typ,source=labels[values[ix].argmax()],
                ms_from_342=4*n,k=342+n//5,after_ms=4*(n%5),gap=values[ix].max()))
    for a,role in enumerate(roles):
        for first,last in cfg['windows']:
            l=(first-342)*5;r=(last-342)*5
            ix=(a,j,slice(l,r));lo=(a,j,l);hi=(a,j,r)
            dj=joint[hi]-joint[lo]
            marks.append(dict(world=w,role=role,start=first,end=last,
                d_world_z=omega[hi]-omega[lo],whole=equiv[hi]-equiv[lo],relative=dj.sum(),
                left=dj[:5].sum(),neck_head=dj[5:9].sum(),right=dj[9:].sum(),
                largest=names[np.argmax(abs(dj))],component=dj[np.argmax(abs(dj))],
                change_mNms=1000*(hz[hi]-hz[lo]),impulse_mNms=1000*impulse[ix].sum(),
                residual_mNms=1000*err[ix].sum()))
        for n in range(415,440):
            ix=a,j,n;hi=a,j,n+1
            row=dict(world=w,role=role,ms=(n+1-430)*4,speed=speed[hi],world_z=omega[hi],whole=equiv[hi],relative=joint[hi].sum(),
                torque_mNm=1000*torque[ix],residual_mNms=1000*err[ix],
                head=bw[ix][1],left=bw[ix][2],right=bw[ix][3])
            for h,name in enumerate(names):
                row[name+'_Nm']=act[ix][h+6]
                row[name+'_rad_s']=v[hi][h+6]
                row[name+'_term']=joint[hi][h]
            snap.append(row)
check('onsets.csv',onsets);check('windows.csv',marks);check('peak.csv',snap)
print('Verified',len(A),'momentum maps,',len(marks),'intervals and',len(snap),'wrench samples')

# Decision sample and end-of-integration sample come from separate meter captures.
with (src/'gate.csv').open() as f:
    packet={(r['role'],int(r['world']),int(r['k'])):r for r in csv.DictReader(f)}
with np.load(src/'handoff-traces.npz') as z:begin=z['bw'][:,:,sel].transpose(0,2,1,3)
points=[];total=[]
for a,role in enumerate(roles):
    for j,w in enumerate(ids):
        for k in range(343,430):
            n=(k-342)*5
            gate=packet[role,w,k]
            np.testing.assert_allclose(begin[a,j,k-342],[float(gate[key]) for key in ['head','left','right']],atol=1e-6)
            solved=bw[a,j,n-1,1];decision=begin[a,j,k-342,0]
            points.append(dict(world=w,role=role,k=k,solved_head=solved,decision_head=decision,
                flag=int(gate['contact']),clock=int(gate['clock']),right_knee=u[a,j,n,12],
                decision_left=begin[a,j,k-342,1],decision_right=begin[a,j,k-342,2],
                different=int((solved>0)!=(decision>0))))
        subset=points[-87:]
        total.append(dict(world=w,role=role,checks=len(subset),different=sum(r['different'] for r in subset)))
assert names[12]=='right_knee'
check('readings.csv',points);check('counts.csv',total)
print('Verified',len(points),'decision pairs;',sum(x['different'] for x in total),'head load presence differences')
