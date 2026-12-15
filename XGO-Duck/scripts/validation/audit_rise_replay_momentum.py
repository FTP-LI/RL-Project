"""Compare frozen command pairs before the first big command gap, handoff and end."""
from core_rise_replay_momentum import *
def order(t):
    return [f'{t}-{block}-{j}-{c}' for block,seq in enumerate(cfg['order'],1) for j,c in enumerate(seq,1)]
def export(meta,t,folder=raw):
    loc=meta['worlds'].index(int(t));arr=[]
    for label in order(t):
        info=meta['arms'][label]
        p=load(folder/(label+'.npz'),info['sha256'])
        z=load(folder/(label+'-solves.npz'),info['tail'])
        np.testing.assert_array_equal(p['k'],np.arange(early(t)[0],early(t)[0]+10))
        np.testing.assert_array_equal(z['sub'][1:],z['post'][:-1,:41])
        np.testing.assert_array_equal(z['sub'][::5,:21],p['q'][:,loc])
        np.testing.assert_array_equal(z['sub'][::5,21:],p['v'][:,loc])
        np.testing.assert_array_equal(z['post'][-1,:21],z['q'][loc])
        np.testing.assert_array_equal(z['post'][-1,21:41],z['v'][loc])
        a={n:z[n] for n in ('ctrl','contacts','count','load_newton','com','constraint','ticks')}
        a['state']=np.vstack((z['sub'],z['post'][-1,:41]))
        for n in ('obs','ages','head','loads','prev'):a[n]=p[n][:,loc]
        for n in ('target','received','motor'):a[n]=p[n]
        arr.append(a)
    count=max(a['contacts'].shape[1] for a in arr)
    for a in arr:a['contacts']=np.pad(a['contacts'],((0,0),(0,count-a['contacts'].shape[1]),(0,0)))
    return {k:np.stack([a[k] for a in arr]) for k in arr[0]}
def verify(meta,t,z):
    loc=meta['worlds'].index(int(t));old=history(t)
    start,end=early(t)
    assert meta['snapshots'][t]==prior['snapshots'][t]
    assert all(np.isfinite(x).all() for x in z.values())
    np.testing.assert_allclose(z['target'],z['received'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['prev'][:,1:],z['received'][:,:-1,loc],atol=2e-5,rtol=0)
    assert abs(z['target'][:,:,loc]-z['prev']).max()<=.040002
    idx={}
    for i,k in enumerate(order(t)):
        c=k[-1];info=meta['arms'][k];prev=idx.setdefault(c,i)
        assert info['physical']==prior['snapshots'][t]['proof']['physical']
        for f in ('batch','sent'):assert info[f]==meta['arms'][order(t)[prev]][f]
        np.testing.assert_array_equal(z['ticks'][i],np.repeat(np.arange(start,start+10),5))
        for f in ('q','v','obs','prev','head','ages'):
            val=z['state'][i,0,:21] if f=='q' else z['state'][i,0,21:] if f=='v' else z[f][i,0]
            np.testing.assert_array_equal(val,old[f][1,0])
        for name in ('received','target'):
            np.testing.assert_array_equal(z[name][i],z[name][prev])
            np.testing.assert_array_equal(np.delete(z[name][i],loc,1),np.delete(z[name][0],loc,1))
            np.testing.assert_array_equal(z[name][i,:,loc],old[name][1 if c=='a' else 2,:10])
        np.testing.assert_array_equal(z['ctrl'][i,4::5,:14],z['motor'][i,:,loc])
    diff=np.max(abs(z['received'][idx['a'],:,loc]-z['received'][idx['b'],:,loc]),1)
    first=onset(diff>2e-5,5)
    assert first!='' and first>0
    nrm=float(np.asarray(old['weight']).flat[0])
    loads=z['load_newton'][:,:,1:4].astype(float)/nrm
    pairs=[]
    for block,seq in enumerate(cfg['order']):
        for a,b in [(0,3),(1,2),(0,1),(3,2)]:
            x,y=4*block+a,4*block+b
            hd=(loads[x,:,0]>0)!=(loads[y,:,0]>0)
            foot=np.max(abs(loads[x,:,1:]-loads[y,:,1:]),1)>.05
            ctrl=np.max(abs(z['ctrl'][x,:,:14]-z['ctrl'][y,:,:14]),1)
            for until,n in [('command',first),('handoff',5*(end-start)),('all',50)]:
                pairs.append(dict(tag=t,block=block+1,one=order(t)[x],two=order(t)[y],kind='same' if seq[a]==seq[b] else 'different',
                    window=until,n=n,head_count=hd[:n].sum(),foot_count=foot[:n].sum(),head_ms=onset(hd[:n]),foot_ms=onset(foot[:n]),
                    ctrl_ms=onset(ctrl[:n]>0),max_ctrl=ctrl[:n].max(),rate_ms=onset(np.linalg.norm(z['state'][x,:n,24:27]-z['state'][y,:n,24:27],axis=1)>.05)))
    return pairs
def main():
    if '--export' in sys.argv:
        meta=read(raw/'results.json')
        meta['traces']={}
        for t in tags:
            z=export(meta,t);verify(meta,t,z)
            path=out/(t+'.npz')
            np.savez_compressed(path,**z);meta['traces'][t]=sha(path)
        (out/'receipt.json').write_bytes((json.dumps(meta,indent=2)+'\n').encode())
    meta=read(out/'receipt.json')
    assert meta['worlds']==prior['worlds'] and len(meta['arms'])==48 and meta['elapsed_controls']==480 and meta['physics_steps']==2400
    pairs=[];counts=[]
    for t in tags:
        rows=verify(meta,t,fixed(t));pairs+=rows
        for w in ('command','handoff','all'):
            for cat in ('same','different'):
                ss=[x for x in rows if x['kind']==cat and x['window']==w]
                assert len(ss)==8
                counts.append(dict(tag=t,window=w,kind=cat,solves=sum(x['n'] for x in ss),head=sum(x['head_count'] for x in ss),
                    feet=sum(x['foot_count'] for x in ss),head_pairs=sum(bool(x['head_count']) for x in ss),foot_pairs=sum(bool(x['foot_count']) for x in ss)))
    emit('pairs',pairs);emit('counts',counts)
    print('Verified 48 restores, 480 controls, 2400 solves and',len(rows)*len(tags),'paired windows')
if __name__=='__main__':main()
