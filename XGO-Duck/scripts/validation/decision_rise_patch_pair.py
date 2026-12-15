"""Reconcile paired right ankle changes, the solved external wrench and all standing outcomes."""
from pathlib import Path
import csv,io,sys,hashlib,json
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-patch-pair'
meta=json.loads((out/'receipt.json').read_bytes())
def emit(name,rows):
    buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader()
    for v in rows:wr.writerow({k:round(float(x),9) if isinstance(x,(float,np.floating)) else x for k,x in v.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
with (out/'summary.csv').open() as f:scores={(v['tag'],v['arm']):v for v in csv.DictReader(f)}
with (out.parent/'rise-history-switch/roster.csv').open() as f:fixed={int(x['world']) for x in csv.DictReader(f)}
assert fixed=={152,176,223,297,404,428,439,677}
detail=[];interval=[];events=[];check=[];gains=[];lost=[];triggered=[]
for tag,snap in meta['snapshots'].items():
    path=out/(tag+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(path) as z:data={k:z[k].astype(float) for k in z.files}
    assert all(np.isfinite(a).all() for a in data.values())
    if snap['eligible']:triggered.append(int(tag))
    q=data['q'];v=data['v'];w,x,y,u=q[:,:,3:7].transpose(2,0,1)
    up=np.stack([2*(x*u-w*y),2*(y*u+w*x),1-2*(x*x+y*y)],-1)
    spin=(v[:,:,3:6]*up).sum(-1)
    err=np.zeros((4,50,3));torque=np.zeros((4,50,4));push=np.zeros((4,50))
    for j,arm in enumerate(meta['order']):
        offset=snap['original'];start=snap['clock']
        for i in range(10):
            obs=data['obs'][j,i]
            sensor=-obs[:3]@obs[3:6]/np.linalg.norm(obs[3:6])
            old=data['normal'][j,i,13]-data['prev'][j,i,13]
            sent=data['received'][j,i,13]-data['prev'][j,i,13]
            applied=abs(old-sent)>2e-6
            assert applied==((start+i) in meta['arms'][tag+'-'+arm]['applied'])
            events.append(dict(tag=tag,arm=arm,k=start+i,age=offset+i,ms=i*20,measured=sensor,spin=spin[j,i],raw_delta=old,sent_delta=sent,
                applied=int(applied),angle=data['q'][j,i,20],target=data['received'][j,i,13],
                head=int(data['head'][j,i]),left_bw=data['loads'][j,i,1],right_bw=data['loads'][j,i,2]))
        for i in range(50):
            count=int(data['count'][j,i]);assert 0<=count<=64
            sub=data['sub'][j,i]
            cont=data['contacts'][j,i,:count]
            groups=cont[:,0].astype(int)
            p=cont[:,1:4]-data['com'][j,i];f=cont[:,4:7]
            assert np.all(f[:,2]>0) and np.all((groups>=0)&(groups<4))
            normal=np.bincount(groups,weights=f[:,2],minlength=4)
            normal[0]=normal.sum()
            tau=np.cross(p,f)[:,2]+cont[:,9]
            for group in range(4):torque[j,i,group]=tau[groups==group].sum()
            rot=data['rot'][j,i].reshape(3,3)
            w0,x0,y0,z0=sub[3:7]
            zproj=np.array([2*(x0*z0-w0*y0),2*(y0*z0+w0*x0),1-2*(x0*x0+y0*y0)])
            np.testing.assert_allclose(rot[2],zproj,atol=2e-6,rtol=0)
            right=groups==3
            axis=rot[:2,0]/np.linalg.norm(rot[:2,0])
            push[j,i]=f[right,:2].sum(0)@axis
            reaction=sub[7:13]
            net=zproj@reaction[3:]+np.cross(sub[:3]-data['com'][j,i],reaction[:3])[2]
            err[j,i]=max(abs(normal-data['load_newton'][j,i])),max(abs(reaction[:3]-f.sum(0))),abs(net-tau.sum())
            detail.append(dict(tag=tag,arm=arm,ms=i*4,count=count,right_n=int(sum(right)),right_force=push[j,i],
               right=torque[j,i,3],left=torque[j,i,2],head=torque[j,i,1],other=torque[j,i,0],
               normal_error=err[j,i,0],force_error=err[j,i,1],torque_error=err[j,i,2]))
        for ms in (20,60,140,200):
            stop=ms//4
            impulse=torque[j,:stop].sum(0)*4
            interval.append(dict(tag=tag,arm=arm,ms=ms,right=impulse[3],left=impulse[2],head=impulse[1],other=impulse[0],
              total=impulse.sum(),forward_N=push[j,:stop].mean(),start_spin=spin[j,0],end_spin=spin[j,ms//20],
              ankle_change=q[j,ms//20,20]-q[j,0,20]))
    assert np.all(err.max(axis=(0,1))<[1e-4,1e-4,1e-5]),err.max(axis=(0,1))
    rescued=[]
    for a,b in ((0,1),(3,2)):
        old,new=[scores[tag,meta['order'][j]] for j in (a,b)]
        def above(values,t,dt=4):
            hit=np.flatnonzero(abs(values)>t)
            return (int(hit[0])+1)*dt if len(hit) else ''
        f=data['sub'][b]-data['sub'][a]
        change=torque[b,:,3]-torque[a,:,3]
        check.append(dict(tag=tag,rep=new['arm'][-1],trigger=new['trigger'],changes=new['steps_changed'],
            ctrl_ms=above(f[:,15],1e-5),angle_ms=above(f[:,13],1e-5),velocity_ms=above(f[:,14],1e-4),
            torque_ms=above(change,1e-4),dJ20=4*change[:5].sum(),dJ60=4*change[:15].sum(),dJ140=4*change[:35].sum(),
            dJ200=4*change.sum(),dSpin20=abs(spin[b,1])-abs(spin[a,1]),dSpin60=abs(spin[b,3])-abs(spin[a,3]),
            dSpin140=abs(spin[b,7])-abs(spin[a,7]),dSpin200=abs(spin[b,10])-abs(spin[a,10]),
            old_good=old['stable'],new_good=new['stable']))
        if old['stable']=='150' and new['stable']!='150':lost.append(tag+'-'+new['arm'])
        rescued.append(bool(int(new['changed']) and int(new['trigger']) and old['stable']!='150' and new['stable']=='150'))
    if all(rescued) and int(tag) in fixed:gains.append(int(tag))
assert (len(detail),len(interval),len(check),len(events))==(800,64,8,160)
for name,rows in [('solves',detail),('impulse',interval),('response',check),('commands',events)]:emit(name,rows)
decision=dict(scope='local',applied=sorted(triggered),gains=gains,lost=lost,eligible_for_full_recheck=len(gains)>=2 and not lost,
              formal_gate_scored=False,learning_updates=0,hardware_io=False)
path=out/'decision.json'
if '--write' in sys.argv:path.write_text(json.dumps(decision,indent=2)+'\n',encoding='utf8',newline='\n')
assert json.loads(path.read_bytes())==decision
print('Verified 800 solved wrenches, 64 impulses, 160 commands and 8 matched pairs:',decision)
