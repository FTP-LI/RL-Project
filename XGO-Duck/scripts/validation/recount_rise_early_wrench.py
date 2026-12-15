"""Recount early yaw impulse around whole-body COM, independently of the experiment runner."""
import csv,hashlib,io,json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-early-wrench'
meta=json.loads((out/'receipt.json').read_bytes())
spec=json.loads((root/'configs/experiments/rise_early_wrench.json').read_bytes())
assert meta['seed']==1257 and not meta['learning_updates'] and not meta['hardware_io']
assert meta['controls']==381 and meta['physics_steps']==1905 and spec['dt']==.004
dt=.004
with (out.parent/'rise-history-switch/early.csv').open() as f:
    historical={(r['role'],int(r['world']),int(r['n'])):r for r in csv.DictReader(f)}
def emit(name,data):
    buf=io.StringIO();wr=csv.DictWriter(buf,list(data[0]),lineterminator='\n')
    wr.writeheader()
    for row in data:wr.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
def up(q):
    w,x,y,z=q[...,3:7].T
    return np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1)
def spin(q,v):return np.sum(up(q)*v[...,3:6],axis=-1)
detail=[];step=[];summary=[];points=[]
for name,s in meta['records'].items():
    fn=out/name
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==meta['files'][name]
    role=s['role'];world=s['world'];k=s['entry']
    assert spec['windows'][role][str(world)]==k
    with np.load(fn) as raw:z={key:raw[key].astype(float) for key in raw}
    assert all(np.isfinite(a).all() for a in z.values()) and z['count'].max()<=64
    q,v,cmd=z['q'],z['v'],z['targets']
    np.testing.assert_array_equal(z['q0'][::5],q[:-1]);np.testing.assert_array_equal(z['v0'][::5],v[:-1])
    for coord in ('q','v'):
        np.testing.assert_array_equal(z[coord+'0'].reshape(13,5,-1)[:,1:],z[coord+'1'].reshape(13,5,-1)[:,:4])
    bodyspin=spin(q,v)
    real=spin(z['q1'],z['v1'])
    dspin=real-spin(z['q0'],z['v0'])
    unit=up(z['q0'])
    torque=np.zeros((65,4));residual=[];nerr=[];ferr=[]
    for i in range(65):
        count=int(z['count'][i])
        active=z['contacts'][i,:count]
        group=active[:,0].astype(int);f=active[:,4:7]
        assert (f[:,2]>0).all() and np.all((group>=0)&(group<4))
        com=z['com'][i];p=active[:,1:4]-com
        terms=np.cross(p,f)[:,2]+active[:,9]
        for j in range(4):torque[i,j]=terms[group==j].sum()
        # Net root translation and yaw about COM must match the summed external wrench.
        reaction=z['constraint'][i,:6]
        check=unit[i]@reaction[3:]+np.cross(z['q0'][i,:3]-com,reaction[:3])[2]
        residual.append(abs(check-torque[i].sum()))
        ferr.append(abs(reaction[:3]-f.sum(0)).max())
        load=np.bincount(group,weights=f[:,2],minlength=4);load[0]=load.sum()
        nerr.append(abs(load-z['normal'][i]).max())
        r=dict(role=role,world=world,n=i//5-3,k=k+i//5-3,ms=(i-15)*4,spin_start=real[i]-dspin[i],spin_end=real[i],
               torque=torque[i].sum(),other=torque[i,0],head=torque[i,1],force_error=ferr[-1],torque_error=residual[-1],normal_error=nerr[-1])
        for j,side in ((2,'left'),(3,'right')):
            used=group==j
            cop=np.average(p[used],axis=0,weights=f[used,2]) if used.any() else None
            r.update({side+'_'+key:value for key,value in dict(count=int(used.sum()),x_mm=cop[0]*1e3 if used.any() else '',
                y_mm=cop[1]*1e3 if used.any() else '',fx=f[used,0].sum(),fy=f[used,1].sum(),bw=load[j]/meta['weight'],
                xy=(p[used,0]*f[used,1]).sum(),yx=-(p[used,1]*f[used,0]).sum(),free=active[used,9].sum(),torque=torque[i,j]).items()})
        detail.append(r)
    for t in range(13):
        n=t-3
        info=dict(role=role,world=world,entry=k,n=n,k=k+n,spin=bodyspin[t],next_spin=bodyspin[t+1],
                   reconstructed_spin=real[5*t+4],spin_error=abs(real[5*t+4]-bodyspin[t+1]),
                   max_joint_error=max(abs(q[t+1,7:]-z['q1'][5*t+4,7:])))
        for j,side in ((0,'left'),(9,'right')):
            info.update({side+'_'+key:value for key,value in dict(target=cmd[t+1,j],increment=cmd[t+1,j]-cmd[t,j],
                position=q[t,7+j],moved=q[t+1,7+j]-q[t,7+j],gap=cmd[t+1,j]-q[t,7+j],
                impulse=torque[t*5:t*5+5,2 if j==0 else 3].sum()*dt*1000).items()})
        if 0<=n<=7:
            ref=historical[role,world,n]
            for key in ['spin']+[x+'_'+v for x in ('left','right') for v in ('target','increment','position','moved','gap')]:
                assert abs(info[key]-float(ref[key]))<2e-6,(n,key)
        step.append(info)
    impulse=torque[15:50].sum(0)*dt*1000
    summary.append(dict(role=role,world=world,entry=k,spin0=bodyspin[3],spin7=bodyspin[10],spin_change=bodyspin[10]-bodyspin[3],
                      left=impulse[2],right=impulse[3],head=impulse[1],other=impulse[0],total=impulse.sum(),
                      peak_force_error=max(ferr),peak_normal_error=max(nerr),peak_torque_error=max(residual),
                      max_spin_error=max(x['spin_error'] for x in step[-13:]),max_joint_error=max(x['max_joint_error'] for x in step[-13:])))
assert (len(summary),len(step),len(detail))==(8,104,520)
for key in ('peak_force_error','peak_normal_error','peak_torque_error','max_spin_error','max_joint_error'):
    print(key,max(r[key] for r in summary))
for name,values in [('summary',summary),('steps',step),('solves',detail)]:emit(name,values)
print('Verified eight reconstructions, 104 controls, 520 contact records and 64 aligned hip pairs')
