"""Project both foot rotations on the inter-ankle tangent, one body at a time."""
from sole_rise_contact_pair import sole,derive,clouds,np,base,sys,hashlib,json,csv,io
dest=base/'records/reports/rise-pivot-contact'
names=['body','hip_yaw','hip_roll','hip_pitch','knee','ankle']

def emit(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:round(float(v),8) if isinstance(v,(np.floating,float)) else v for k,v in row.items()})
    path=dest/(name+'.csv')
    if '--export' in sys.argv:path.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert path.read_text(encoding='utf8')==buf.getvalue(),name

def calc(q,v,points=None):
    left,right=[sole(q,v,leg,pts) for leg,pts in zip([0,9],clouds)]
    arm=left['anchor']-right['anchor']
    unit=np.cross([0,0,1],arm)/np.square(arm[:,:2]).sum(1)[:,None]
    values=derive(q,v)[0]
    total=np.zeros(len(q));data={k:values[k] for k in ['line','spin','speed']}
    for side,d,sign in [('L',left,1),('R',right,-1)]:
        N=sign*unit
        terms=d['terms']
        linear=d['linear']
        if points is not None:
            # Use the velocity of the material point at the pressure centre.
            from turn_rise_contact_pair import rotation,mul,skew,axis
            A=rotation(q[:,3:7]);omega=[mul(A,v[:,3:6])]
            for j in range(0 if side=='L' else 9,5 if side=='L' else 14):
                a=axis[j];K=skew(a);phi=q[:,7+j,None,None]
                omega.append((A@a)*v[:,6+j,None])
                A=A@(np.eye(3)+np.sin(phi)*K+(1-np.cos(phi))*(K@K))
            terms=np.cross(np.stack(omega),d['anchor']-points[side])
            linear=d['ankle_v']+np.cross(d['omega'],points[side]-d['anchor'])
        c=(terms*N).sum(2)
        moving=(linear*N).sum(1)
        np.testing.assert_allclose(c.sum(0)+moving,(d['ankle_v']*N).sum(1),atol=1e-9)
        total+=moving+c.sum(0)
        data[side+'_point']=moving;data[side+'_pivot']=c.sum(0)
        for n,u in zip(names,c):data[side+'_'+n]=u
    np.testing.assert_allclose(total,values['line'],atol=1e-8)
    data['relative']=data['L_point']+data['R_point']
    return data

def main():
    rows=[]
    for source in ['rise-load-timing','rise-contact-pair']:
        path=dest.parent/source
        meta=json.loads((path/'receipt.json').read_bytes())
        for tag in ['297','677','439']:
            f=path/(tag+'.npz')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['traces'][tag]
            with np.load(f) as z:
                snap=meta['snapshots'][tag];k=np.arange(360,424);ix=k-snap['clock']
                assert min(ix)>=0
                for j,arm in enumerate(snap['order']):
                    q=z['q'][j,ix].astype(float);v=z['v'][j,ix].astype(float)
                    values=calc(q,v)
                    for i,t in enumerate(k):
                        rows.append(dict(source=source,tag=tag,arm=arm,k=t,**{key:val[i] for key,val in values.items()},
                            R_bw=z['loads'][j,ix[i],2],L_bw=z['loads'][j,ix[i],1],
                            R_pitch_cmd=z['received'][j,ix[i],11],R_knee_cmd=z['received'][j,ix[i],12],R_ankle_cmd=z['received'][j,ix[i],13]))
    assert len(rows)==1920
    emit('prior',rows)
    print('Recomputed',len(rows),'archived ankle rates, with six terms on each side.')
if __name__=='__main__':main()
