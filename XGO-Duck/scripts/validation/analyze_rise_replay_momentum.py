"""Align historical solver timestamps, frozen-command comparisons and measured wrench sums."""
from momentum_rise_replay_momentum import *
H=load(out/'momentum.npz',(out/'momentum.sha256').read_text().strip())
def table(p):
    with p.open() as fp:return list(csv.DictReader(fp))
height=table(out.parent/'rise-feedback-head/diff.csv')
def gap(a):return np.linalg.norm(a[1].astype(float)-a[0].astype(float),axis=-1)
hist=[];signals=[];starts=[];pairs=[];balance=[];torques=[]
for t in tags:
    z=history(t);start,end=early(t);n=(end-start)*5
    h=H[t+'_history'];data=source(t,'history')
    np.testing.assert_allclose((H[t+'_A']@data[...,21:,None])[...,0],h,rtol=0,atol=1e-10)
    h=h[:,:n+1]*1000;hd=gap(h)
    rows=[x for x in height if x['tag']==t];assert len(rows)==n+1
    force=z['sub'][1:3,:n+1,47:50].astype(float)
    for i,x in enumerate(rows):
        assert int(x['ms'])==4*(i-n)
        diff=force[1,i]-force[0,i];dh=h[1,i]-h[0,i]
        hist.append(dict(tag=t,step=start+i//5,in_step_ms=4*(i%5),elapsed=i*4,ms=int(x['ms']),
                up_um=x['heave_um'],rot_um=x['rotation_um'],head_um=x['delta_um'],
                head_bw=diff[0],left_bw=diff[1],right_bw=diff[2],Hx=dh[0],Hy=dh[1],Hz=dh[2],H_norm=hd[i],
                gyro_gap=gap(data[:,:,24:27])[i]))
    for i in range(end-start+1):
        o=z['obs'][1:3,i];diff=z['received'][2,i]-z['received'][1,i]
        signals.append(dict(tag=t,step=start+i,ms=(start+i-end)*20,gyro_gap=gap(o[:,:3]),gravity_gap=gap(o[:,3:6]),
              observed_joint_max=abs(o[1,6:20]-o[0,6:20]).max(),observed_velocity_max=abs(o[1,20:34]-o[0,20:34]).max(),
              head_a=int(z['head'][1,i]),head_b=int(z['head'][2,i]),left_bw=z['loads'][2,i,1]-z['loads'][1,i,1],
              right_bw=z['loads'][2,i,2]-z['loads'][1,i,2],gyro_age_a=z['ages'][1,i,0],gyro_age_b=z['ages'][2,i,0],
              delivered_max=abs(diff).max()))
    rec=dict(tag=t,start=start,end=end)
    for key in ['heave_um','rotation_um']:
        for label,eps in [('nonzero',0),('tenth',.1),('one',1)]:
            rec[key+'_'+label]=next((int(x['ms']) for x in rows if abs(float(x[key]))>eps),'')
    for k,u0,threshold in [('momentum',hd,0),('momentum_001',hd,.01),('foot',np.max(abs(force[1,:,1:]-force[0,:,1:]),1),.05),('head',abs(force[1,:,0]-force[0,:,0]),.05)]:
        rec[k]=next((4*(i-n) for i in range(n) if u0[i]>threshold),'')
    starts.append(rec)
    for mode,fn in [('fixed','pairs'),('motor','motor-pairs')]:
        inp=fixed(t) if mode=='fixed' else load(out/('motor-'+t+'.npz'),read(out/'motor.json')['traces'][t])
        L=H[t+'_'+mode]*1000
        c=inp['contacts'].astype(float)
        assert not np.any(c[...,6]<0)
        arm=c[...,1:4]-inp['com'][:,:,None,:]
        T=np.cross(arm,c[...,4:7])+c[...,7:10]
        moments=[]
        for g in range(4):
            mask=c[...,0]==g
            # Channel 0 reports all normal forces, not just unlabelled floor contacts.
            np.testing.assert_allclose((c[...,6]*mask).sum(2) if g else c[...,6].sum(2),inp['load_newton'][:,:,g],rtol=0,atol=1e-4)
            moments.append((T*mask[...,None]).sum(2))
        M=np.stack(moments,axis=2)
        dL=np.diff(L,axis=1);torque=4*M.sum(2)
        err=np.linalg.norm(dL-torque,axis=-1)
        balance.append(dict(tag=t,mode=mode,n=err.size,median_residual=np.median(err),max_residual=err.max(),
              median_delta_H=np.median(np.linalg.norm(dL,axis=-1)),max_delta_H=np.linalg.norm(dL,axis=-1).max()))
        for rec in table(out/(fn+'.csv')):
            if rec['tag']!=t or rec['window']!='handoff':continue
            indices=[(int(rec[k].split('-')[1])-1)*4+int(rec[k].split('-')[2])-1 for k in ['one','two']]
            x,y=indices
            d=gap(L[indices,:n+1])
            mom=M[y,:n]-M[x,:n]
            peak=np.linalg.norm(mom,axis=-1).max(0)*1000
            pairs.append(dict(tag=t,mode=mode,one=rec['one'],two=rec['two'],kind=rec['kind'],n=n,
                  head_count=rec['head_count'],foot_count=rec['foot_count'],peak_H=d.max(),head_mNm=peak[1],
                  left_mNm=peak[2],right_mNm=peak[3],first_head=rec['head_ms'],first_H_001=onset(d>.01)))
            if rec['kind']=='same':
                for i in range(n):
                    torques.append(dict(tag=t,mode=mode,one=rec['one'],two=rec['two'],elapsed=4*i,
                        dH_before=d[i],dH_after=d[i+1],head_mNm=1000*np.linalg.norm(mom[i,1]),
                        left_mNm=1000*np.linalg.norm(mom[i,2]),right_mNm=1000*np.linalg.norm(mom[i,3])))
for key,a in [('history',hist),('signals',signals),('starts',starts),('momentum-pairs',pairs),('balance',balance),('torque',torques)]:emit(key,a)
print('Verified 300 historical states and',len(pairs),'paired momentum paths, 4800 solve intervals')
