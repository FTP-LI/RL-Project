"""Resolve world vertical spin and the angular motion of the line between the two ankle axes."""
from pathlib import Path
import numpy as np
import json,hashlib,csv,io,sys
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-contact-pair'
past=out.parent/'rise-load-timing'
geom=out.parent/'rise-contact-phase/geometry.npz'
cfg=json.loads((base/'configs/experiments/rise_contact_pair.json').read_bytes())
assert hashlib.sha256(geom.read_bytes()).hexdigest()==cfg['sources'][geom.relative_to(base).as_posix()]
with np.load(geom) as mesh:axis,anchor=mesh['axes'],mesh['anchors']
def emit(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
def mul(A,x):return np.einsum('nij,nj->ni',A,x)
def skew(a):
    x,y,z=a
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
def rotation(q):
    w,x,y,z=(q/np.linalg.norm(q,axis=1)[:,None]).T
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                     2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],1).reshape(-1,3,3)
def ankle(q,v,rot,leg):
    # A point on each ankle axis. Rotation of the foot itself does not move the axis.
    A=rot.copy();p=q[:,:3].copy();screws=[]
    for j in range(leg,leg+4):
        a=axis[j];b=anchor[j];phi=q[:,7+j,None,None]
        K=skew(a);R=np.eye(3)+np.sin(phi)*K+(1-np.cos(phi))*(K@K)
        screws.append((j,A@a,p+A@b))
        p+=mul(A,b-R@b)
        A=A@R
    P=p+A@anchor[leg+4]
    terms=[np.cross(w,P-o)*v[:,j+6,None] for j,w,o in screws]
    return P,terms
def derive(q,v):
    rot=rotation(q[:,3:7]);omega=mul(rot,v[:,3:6])
    speed=np.linalg.norm(omega,axis=1)
    spin=omega[:,2];horizontal=np.linalg.norm(omega[:,:2],axis=1)
    np.testing.assert_allclose(np.hypot(horizontal,spin),np.linalg.norm(v[:,3:6],axis=1),atol=1e-10)
    l,L=ankle(q,v,rot,0);r,R=ankle(q,v,rot,9)
    arm=l-r
    norm=(arm[:,:2]**2).sum(1)
    assert norm.min()>1e-8
    def rate(m):return np.cross(arm,m)[:,2]/norm
    body=rate(np.cross(omega,arm))
    line=rate(np.cross(omega,arm)+sum(L)-sum(R))
    pairs=[rate(a-b) for a,b in zip(L,R)]
    np.testing.assert_allclose(line,body+sum(pairs),atol=1e-10)
    return dict(speed=speed,spin=spin,other=horizontal,line=line,body=body,hip_yaw=pairs[0],hip_roll=pairs[1],
          hip_pitch=pairs[2],knee=pairs[3],distance_mm=np.sqrt(norm)*1000),l,r
def native(q,v,l,r,line):
    import mujoco as mj
    path=base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['model_hash']
    m=mj.MjModel.from_binary_path(str(path));d=mj.MjData(m)
    jac=np.zeros((3,m.nv))
    for i in range(len(q)):
        d.qpos[:]=q[i];mj.mj_normalizeQuat(m,d.qpos);mj.mj_fwdPosition(m,d)
        vel=[]
        for name,pos in [('left',l[i]),('right',r[i])]:
            j=m.joint('robot/'+name+'_ankle').id
            np.testing.assert_allclose(pos,d.xanchor[j],atol=1e-10,rtol=0)
            mj.mj_jac(m,d,jac,None,pos,m.jnt_bodyid[j]);vel.append(jac@v[i])
        a=l[i]-r[i]
        np.testing.assert_allclose(np.cross(a,vel[0]-vel[1])[2]/(a[:2]@a[:2]),line[i],atol=1e-9,rtol=0)
def main():
    rows=[];turn=[];repeats=[];initial=[];crossings=[]
    for kind,folder in [('previous',past),('current',out)]:
        meta=json.loads((folder/'receipt.json').read_bytes())
        with (folder/'summary.csv').open() as f:summary={(x['tag'],x['arm']):x for x in csv.DictReader(f)}
        for tag,snap in meta['snapshots'].items():
            file=folder/(tag+'.npz')
            assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['traces'][tag]
            with np.load(file) as f:z=dict(f)
            for j,arm in enumerate(snap['order']):
                if not arm.startswith('original') and tag!='297':continue
                k0=snap['clock']
                if arm.startswith('original'):
                    initial.append((tag,snap['motion'],snap['proof']['physical']['state_sha256'],snap['command']))
                    repeats.append(dict(tag=tag,kind=kind,arm=arm,first=k0,stable=summary[tag,arm]['stable']))
                if tag!='297':continue
                q=z['q'][j].astype(float);v=z['v'][j].astype(float)
                vals,l,r=derive(q,v)
                if '--native' in sys.argv:native(q,v,l,r,vals['line'])
                ks=np.arange(k0,551);speed=vals['speed'];mask=(ks>=401)&(speed>1)
                failures=ks[mask]
                row=dict(kind=kind,arm=arm)
                peak=np.argmax(np.where(ks>=401,speed,-1))
                turn.append(dict(**row,stable=summary[tag,arm]['stable'],miss_speed=len(failures),
                    first=failures[0] if len(failures) else '',last=failures[-1] if len(failures) else '',
                    peak=ks[peak],peak_speed=speed[peak],peak_spin=vals['spin'][peak],peak_other=vals['other'][peak],
                    vertical_over=int((abs(vals['spin'][mask])>1).sum()),horizontal_over=int((vals['other'][mask]>1).sum())))
                # First sample in the final continuous run toward the sign at the peak.
                # A comparison marker, not a threshold added to the score.
                def start_of_sign(x,sign):
                    if sign*x[peak]<=0:return ''
                    last=np.flatnonzero(sign*x[:peak]<=0)
                    return int(ks[int(last[-1])+1]) if len(last) else int(ks[0])
                crossings.append(dict(kind=kind,arm=arm,peak=ks[peak],
                     negative_line=start_of_sign(vals['line'],-1),negative_spin=start_of_sign(vals['spin'],-1),
                     right_positive=start_of_sign(v[:,15],1),
                     spin_390=vals['spin'][390-k0],line_390=vals['line'][390-k0],
                     spin_391=vals['spin'][391-k0],line_391=vals['line'][391-k0],
                     spin_401=vals['spin'][401-k0],line_401=vals['line'][401-k0]))
                for i,k in enumerate(ks):
                    rec=dict(**row,k=k,from401=k-401,from_first=k-failures[0] if len(failures) else '')
                    rec.update({n:t[i] for n,t in vals.items()})
                    for n,h in [('left',0),('right',9)]:
                        rec[n+'_q']=q[i,h+7];rec[n+'_v']=v[i,h+6]
                        rec[n+'_cmd']=z['received'][j,i,h] if k<550 else ''
                        rec[n+'_load']=z['loads'][j,i,1+int(h==9)]
                    rows.append(rec)
    for tag in {a[0] for a in initial}:
        match=[a for a in initial if a[0]==tag]
        assert len(match)==4 and len(set(match))==1
    for name,table in [('crossings',crossings),('turn',turn),('axes',rows),('repeat',repeats)]:emit(name,table)
    print('Verified',len(rows),'axis decompositions and',len(repeats),'matched original trajectories.')
if __name__=='__main__':main()
