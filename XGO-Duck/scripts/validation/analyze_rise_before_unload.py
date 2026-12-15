"""Check clock and handoff alignment, including both actual and observed channels."""
from extract_rise_before_unload import *
joints=[0,1,2,3,4,9,10,11,12,13]
def signals(z,i,w):
    j=ids.index(w)
    v={k:a[i,:,j].astype(float) for k,a in z.items() if a.ndim>2}
    o=v['obs'];q=v['qpos'];g=-o[:,3:6]
    pitch=np.degrees(np.arctan2(-g[:,0],g[:,2]))
    side=np.degrees(np.arctan2(g[:,1],g[:,2]))
    spin=(o[:,:3]*g).sum(-1)/np.linalg.norm(g,axis=1)
    data={'left':v['loads'][:,1],'right':v['loads'][:,2],'pitch':pitch,'side':side,'spin':spin}
    a,b,c,d=q[:,3:7].T
    up=np.stack([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],axis=1)
    data['true_spin']=(up*v['qvel'][:,3:6]).sum(-1)
    for l in joints:
        for kind,x in [('target',v['target'][:,l]),('angle',q[:,7+l]),('speed',v['qvel'][:,6+l]),
                       ('sensed',o[:,6+l]+common.home[l]),('previous',v['prev'][:,l])]:
            data[names[l]+'_'+kind]=x
    return int(z['entry'][i,j]),data
def first(delta,t):
    ok=(delta>=t).astype(int)-(delta<=-t).astype(int)
    ix=np.flatnonzero(abs(np.convolve(ok,np.ones(cfg['hold']),mode='valid'))==cfg['hold'])
    return int(ix[0]) if len(ix) else None
def main():
    z=dataset();j=ids.index(677)
    assert list(runs[8])+[677]==cfg['reference'] and np.flatnonzero(z['stable'][:30,j]==150).tolist()==[8]
    r,ref=signals(z,8,677)
    record=[];gaps=[];events=[]
    for i,label,cut in [(8,'reference',400),(32,'A',390),(33,'B',385)]:
        e,vals=signals(z,i,677)
        for n,k in enumerate(step):
            record.append(dict(path=label,k=k,age=k-e,stable=z['stable'][i,j],**{l:x[n] for l,x in vals.items()}))
        if i==8:continue
        loss=next(k for k in step if k>cut and vals['left'][k-342]<.1)
        pos=z['target'][i,:,j,13]-z['prev'][i,:,j,13]
        mask=(step>=e+30)&(step<loss)&(vals['left']>=.1)&(vals['right']>=.1)&(z['head'][i,:,j]==0)&(pos>2e-5)
        assert step[mask][-1]==cut
        events.append(dict(path=label,entry=e,last_ankle=cut,loss=loss,ms=(loss-cut)*20))
        for clock in ['step','age']:
            offset=0 if clock=='step' else r-e
            k=np.arange(max(e,r-offset),cut+1)
            for name,x in vals.items():
                unit=('force' if name in ('left','right') else 'degree' if name in ('pitch','side')
                      else 'rate' if name.endswith(('spin','speed')) else 'angle')
                delta=x[k-342]-ref[name][k+offset-342]
                for scale in cfg['scales']:
                    idx=first(delta,cfg['tolerances'][unit]*scale)
                    gaps.append(dict(path=label,clock=clock,scale=scale,signal=name,until=cut,
                        k=k[idx] if idx is not None else '',ref=k[idx]+offset if idx is not None else '',
                        age=k[idx]-e if idx is not None else '',delta=delta[idx] if idx is not None else ''))
    common.emit('aligned',record);common.emit('gaps',gaps);common.emit('events',events)
    ankle=[]
    for t in rows(prior/'commands.csv'):
        k=int(t['k'])
        if t['role']!='phase-a' or t['world']!='297' or not 375<=k<=382:continue
        n=k-342;j=ids.index(297)
        p,u,q,v=[float(z[key][32,n,j,-1]) for key in ['prev','target','qpos','qvel']]
        normal=float(t['normal'])
        np.testing.assert_allclose([p,u,q,v],[float(t[k]) for k in ['previous','received','angle','velocity']],atol=2e-6)
        if k==379:assert abs(normal-p-.04)<1e-6 and abs(u-p)<1e-6
        ankle.append(dict(k=k,previous=p,normal=normal,sent=u,angle=q,speed=v,normal_gap=normal-q,
            sent_gap=u-q,next_motion=z['qpos'][32,n+1,j,-1].item()-q,next_speed=z['qvel'][32,n+1,j,-1]))
    assert len(ankle)==8
    common.emit('ankle',ankle);print(events)
if __name__=='__main__':main()
