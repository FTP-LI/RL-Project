"""Validate each contact before resolving the moments about the vertical through the centre of mass."""
from pathlib import Path
import csv,json,sys,hashlib,io
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-turn-wrench'
src=base/'records/evaluations'/out.name
old=src.parent/'rise-knee-phase'
roles=['phase-a','phase-b']
worlds=[297,677,439,465]
limits=[(374,380),(380,386),(386,394),(394,402)]
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def check(f,data):
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n');w.writeheader()
    for row in data:w.writerow({k:round(float(v),8) if isinstance(v,(np.floating,float)) else v for k,v in row.items()})
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_bytes()==buf.getvalue().encode(),f
def rotation(a):
    w,x,y,z=(a/np.linalg.norm(a,axis=1)[:,None]).T
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],1).reshape(-1,3,3)
def pack(name,f,hashvalue,values):
    assert sha(f)==hashvalue
    h=values['count'].max()
    assert h<=values['contacts'].shape[-2] and not np.any(values['contacts'][...,h:,:])
    values['contacts']=values['contacts'][...,:h,:]
    np.savez_compressed(out/(name+'.npz'),**values,source_sha256=hashvalue)
def export():
    from review_standing_transfer_repeatability import window,verified,motor
    node=read(base/'project.json')['goal_execution']['rise_turn_wrench']
    coll=read(verified(src/'collection.json',node['collection_sha256']))
    for role in roles:
        b=coll['branches'][role]
        a=window(src/role,b,340,403)
        sent,_=motor(src/role,b)
        path=src/role/'standing-wrench.npz'
        with np.load(path) as z:
            np.testing.assert_array_equal(z['worlds'],worlds)
            np.testing.assert_array_equal(z['control'],np.repeat(np.arange(340,403),5))
            np.testing.assert_array_equal(z['q'][::5],a['qpos'][:-1,worlds])
            np.testing.assert_array_equal(z['v'][::5],a['qvel'][:-1,worlds])
            np.testing.assert_array_equal(z['q1'][4::5],a['qpos'][1:,worlds])
            np.testing.assert_array_equal(z['v1'][4::5],a['qvel'][1:,worlds])
            np.testing.assert_allclose(z['dt'],.004,rtol=0,atol=2e-6)
            data=dict(z)
            data['sent']=sent[240:303,worlds]
            pack(role,path,b['standing_wrench_sha256'],data)
    meta=read(out.parent/'rise-knee-phase/receipt.json')
    for name in ('alternate-a','alternate-b'):
        p=old/('677-'+name+'-550.npz')
        with np.load(p) as z:
            assert np.array_equal(z['ticks'][50:],np.repeat(np.arange(360,424),5))
            j=slice(0,215)
            values=dict(control=z['ticks'][50:265],q=z['sub'][50:265,:21],v=z['sub'][50:265,21:41],
                        count=z['count'][j],contacts=z['contacts'][j],constraint=z['constraint'][j],com=z['com'][j],normal=z['load_newton'][j])
        pack(name,p,meta['arms']['677-'+name]['tail'],values)
def solve(z):
    F=z['contacts'].astype(float)
    keep=np.arange(F.shape[1])<z['count'][:,None]
    assert np.isfinite(F).all() and not np.any(F[~keep]) and np.all(F[:,:,6][keep]>0)
    pos,force,direct=F[:,:,1:4],F[:,:,4:7],F[:,:,7:]
    com=z['com'].astype(float)
    t=np.cross(pos-com[:,None,:],force)+direct
    ref=z['constraint'].astype(float);q=z['q'].astype(float)
    torque=np.einsum('nij,nj->ni',rotation(q[:,3:7]),ref[:,3:])+np.cross(q[:,:3]-com,ref[:,:3])
    err_f=np.max(abs(force.sum(1)-ref[:,:3]),axis=1)
    err_t=np.max(abs(t.sum(1)-torque),axis=1)
    assert err_f.max()<1e-3 and err_t.max()<1e-4,(err_f.max(),err_t.max())
    normal=z['normal'].astype(float)
    np.testing.assert_allclose(normal[:,0],force[:,:,2].sum(1),atol=1e-3,rtol=0)
    data=dict(total_Nm=t[:,:,2].sum(1),err_N=err_f,err_Nm=err_t)
    for index,name in enumerate(['other','head','left','right']):
        mask=keep&(F[:,:,0]==index)
        depth=force[:,:,2]*mask
        load=depth.sum(1)
        if index:np.testing.assert_allclose(load,normal[:,index],atol=1e-3,rtol=0)
        data[name+'_N']=load
        data[name+'_Nm']=(t[:,:,2]*mask).sum(1)
        if index<2:continue
        p=(pos*depth[:,:,None]).sum(1)/np.where(load>0,load,1)[:,None]
        h=(force*mask[:,:,None]).sum(1)
        for j,dimension in enumerate('xy'):
            data[name+'_'+dimension+'_mm']=np.where(load>0,(p-com)[:,j]*1000,np.nan)
            data[name+'_F'+dimension+'_N']=h[:,j]
        data[name+'_centre_Nm']=np.cross(p-com,h)[:,2]
        data[name+'_couple_Nm']=((np.cross(pos-p[:,None,:],force)+direct)[:,:,2]*mask).sum(1)
        np.testing.assert_allclose(data[name+'_centre_Nm']+data[name+'_couple_Nm'],data[name+'_Nm'],atol=1e-10,rtol=0)
    return data
if __name__=='__main__':
    if '--export' in sys.argv:export()
    loads={(r['role'],int(r['world']),int(r['k'])):r for r in rows(out/'loads.csv')}
    tables=[];phases=[];audit=[]
    for role in ('alternate-a','alternate-b',*roles):
        fresh=role in roles
        with np.load(out/(role+'.npz')) as z:
            d=dict(z)
        k=d['control']
        np.testing.assert_array_equal(k,np.repeat(np.arange(340 if fresh else 360,403),5))
        if fresh:
            np.testing.assert_array_equal(d['worlds'],worlds)
            np.testing.assert_array_equal(d['q1'][:-1],d['q'][1:])
            np.testing.assert_array_equal(d['v1'][:-1],d['v'][1:])
            assert np.isfinite(d['motor']).all() and np.isfinite(d['feet_rotation']).all()
        for j,w in enumerate(worlds if fresh else [677]):
            packet={key:d[key][:,j] if fresh else d[key] for key in ('q','v','count','contacts','constraint','com','normal')}
            data=solve(packet)
            if fresh:
                for key in k[::5]:
                    m=loads[role,w,key]
                    np.testing.assert_allclose(d['sent'][int(key)-340,j,1],float(m['hip_target']),atol=2e-5,rtol=0)
                    np.testing.assert_allclose(d['q'][5*(int(key)-340),j,2],float(m['height_m']),atol=1e-6,rtol=0)
            info=dict(role=role,world=w)
            audit.append(dict(**info,samples=len(k),contacts=int(packet['count'].sum()),max_force_error=float(data['err_N'].max()),max_moment_error=float(data['err_Nm'].max())))
            for a,step in enumerate(k):
                vals={key:v[a] if np.isfinite(v[a]) else '' for key,v in data.items()}
                tables.append(dict(**info,k=step,ms=(a%5)*4,**vals))
            for lo,hi in limits:
                choose=(k>=lo)&(k<hi)
                assert choose.sum()==5*(hi-lo)
                # 4 ms times N m gives mN m s. No repeated endpoint.
                phases.append(dict(**info,lo=lo,hi=hi,**{key[:-3]+'_mNms':v[choose].sum()*4 for key,v in data.items() if key.endswith('_Nm') and key!='err_Nm'}))
    check(out/'wrenches.csv',tables);check(out/'impulses.csv',phases);check(out/'balance.csv',audit)
    print('Verified',len(tables),'solver records and',len(phases),'angular impulses')
