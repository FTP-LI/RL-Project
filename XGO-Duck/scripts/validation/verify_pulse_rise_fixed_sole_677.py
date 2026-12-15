"""Check the pulse against the unmodified packet and report all 30 post-trigger solves."""
from audit_rise_fixed_sole_677 import out,raw,read,sha,emit,load,sys,np,json,base
from sole_rise_fixed_sole_677 import sole,solve
def short_trace(z,i,t,role):
    a=z['sub'][i].astype(float)
    np.testing.assert_array_equal(z['ticks'][i],np.repeat(np.arange(365 if exact else 363,371),5))
    force=solve(dict(q=a[:,:21],contacts=z['contacts'][i],count=z['count'][i],constraint=z['constraint'][i],
        com=z['com'][i],normal=z['load_newton'][i]))
    _,_,point,v,_=sole(a[:,:21],a[:,21:41])
    return [dict(tag=t,arm=role,ms=j*4+(40 if exact else 0),left_N=force['left_N'][j],right_N=force['right_N'][j],
        left_mNm=1000*force['left_Nm'][j],total_mNm=1000*force['total_Nm'][j],
        low_um=point[j,2]*1e6,vz_mm_s=1000*v[j,2],body_speed=np.linalg.norm(a[j,24:27])) for j in range(len(a))]
exact='--exact' in sys.argv
prefix='exact' if exact else 'pulse'
path=raw/prefix
prior=read(out/'receipt.json')
cfg=read(base/'records/experiments'/out.name/(prefix+'.json'))
def export(m,t):
    rows=[]
    for role in m['order']:
        key=t+'-'+role
        a=m['arms'][key]
        p=load(path/(key+'.npz'),a['sha256'])
        z=load(path/(key+'-solves.npz'),a['tail'])
        np.testing.assert_array_equal(p['k'],np.arange(365 if exact else 363,371))
        d={k:z[k] for k in ['sub','post','ctrl','ticks','contacts','count','com','constraint','load_newton']}
        for k in ('target','received'):d[k]=p[k]
        d['feet']=p['feet'][:,m['worlds'].index(677)]
        rows.append(d)
    width=max(x['contacts'].shape[1] for x in rows)
    for d in rows:
        d['contacts']=np.pad(d['contacts'],((0,0),(0,width-d['contacts'].shape[1]),(0,0)))
    return {k:np.stack([x[k] for x in rows]) for k in rows[0]}
def check(m,t,z):
    tag=t[:-1];src=load(out/(tag+'.npz'),prior['traces'][tag])
    ix=m['worlds'].index(677);h=prior['order'].index(t[-1]+'1')
    a,=[x for x in prior['starts'] if x['tag']==tag]
    b,=[x for x in m['starts'] if x['tag']==t]
    if exact:
        assert a['physical']==b['origin'] and b['physical']['counters']==[365,1825]
        assert len(b['archive'])==64
    else:assert (a['physical'],a['archive'])==(b['physical'],b['archive'])
    start=0 if exact else 10
    n=30+start
    ix0=0 if exact else 2
    base=2-ix0
    assert m['order']==['base1','change1','change2','base2']
    assert z['sub'].shape==(4,n,41) and all(np.isfinite(x).all() for x in z.values())
    np.testing.assert_array_equal(z['sub'][:,0],np.repeat(z['sub'][:1,0] if exact else src['sub'][h:h+1,0],4,0))
    np.testing.assert_array_equal(z['ctrl'][:,0],np.repeat(z['ctrl'][:1,0] if exact else src['ctrl'][h:h+1,0],4,0))
    np.testing.assert_array_equal(z['ctrl'][:,:,0:14],z['post'][:,:,47:61])
    np.testing.assert_array_equal(z['ctrl'][:,1:,14:],z['post'][:,:-1,61:])
    np.testing.assert_array_equal(z['sub'][:,1:],z['post'][:,:-1,:41])
    original=src['received'][h,base:8]
    expected=np.repeat(src['target'][h:h+1,base:8],4,0)
    expected[1:3,ix0,ix,4]+=cfg['delta']
    np.testing.assert_array_equal(z['target'],expected)
    np.testing.assert_allclose(z['received'],expected,atol=2e-5,rtol=0)
    assert abs(np.diff(z['received'],axis=1)).max()<=.040002
    for i,j in [(0,3),(1,2)]:
        np.testing.assert_array_equal(z['received'][i],z['received'][j])
        assert m['arms'][t+'-'+m['order'][i]]['batch']==m['arms'][t+'-'+m['order'][j]]['batch']
    stats=[];traces=[]
    for i,role in enumerate(m['order']):
        assert m['arms'][t+'-'+role]['physical']==b['physical']
        delta=z['received'][i].astype(float)-original
        expected_change=i in (1,2)
        assert bool(np.any(delta))==expected_change
        if expected_change:
            assert np.count_nonzero(delta)==1 and abs(delta[ix0,ix,4]+.001)<1e-6
        curves=short_trace(z,i,t,role)
        traces+=curves
        left=z['load_newton'][i,start:,2];right=z['load_newton'][i,start:,3]
        stats.append(dict(tag=t,role=role,delta_mrad=delta[ix0,ix,4]*1000,
              left_zero=int((left==0).sum()),right_zero=int((right==0).sum()),both=int(((left>0)&(right>0)).sum()),
              left_peak=left.max(),right_peak=right.max(),peak_rate=max(x['body_speed'] for x in curves[start:]),
              end_rate=np.linalg.norm(z['post'][i,-1,24:27]),left_zero_ms=' '.join(map(str,40+4*np.flatnonzero(left==0)))))
    details=[]
    for a,b in [(0,1),(3,2)]:
        diff=z['sub'][b].astype(float)-z['sub'][a]
        details.append(dict(tag=t,pair=m['order'][a][-1],before_joint_urad=abs(diff[start,7:21]).max()*1e6,
            before_rate=np.linalg.norm(diff[start,24:27]),ctrl40_mNm=1000*float(z['ctrl'][b,start,4]-z['ctrl'][a,start,4]),
            ctrl44_mNm=1000*float(z['ctrl'][b,start+1,4]-z['ctrl'][a,start+1,4]),
            ankle60_urad=diff[start+5,11]*1e6,ankle68_urad=diff[start+7,11]*1e6,
            left60_N=traces[b*n+start+5]['left_N']-traces[a*n+start+5]['left_N'],
            left68_N=traces[b*n+start+7]['left_N']-traces[a*n+start+7]['left_N']))
    x,y,v,w=[r['left_zero'] for r in stats]
    return stats,traces,details,dict(tag=t,base1=x,base2=w,change1=y,change2=v,
        gain=int(x>0 and w>0 and y==v==0),loss=int((x==0 and y>0) or (w==0 and v>0)))
if __name__=='__main__':
    if '--export' in sys.argv:
        meta=read(path/'results.json');meta['traces']={}
        for t in cfg['tags']:
            f=out/(prefix+'-'+t+'.npz')
            np.savez_compressed(f,**export(meta,t));meta['traces'][t]=sha(f)
        (out/(prefix+'.json')).write_bytes((json.dumps(meta,indent=2)+'\n').encode())
        sys.argv.append('--write')
    m=read(out/(prefix+'.json'))
    assert m['elapsed_controls']==(200 if exact else 256) and m['physics_steps']==(1000 if exact else 1280) and not m['hardware_io'] and not m['learning_updates']
    s=[];r=[];d=[];pairs=[]
    for t in cfg['tags']:
        u,x,v,w=check(m,t,load(out/(prefix+'-'+t+'.npz'),m['traces'][t]))
        s+=u;r+=x;d+=v;pairs.append(w)
    assert len(s)==32 and len(r)==(960 if exact else 1280) and len(d)==16
    for f,rows in [('pulse-scores',s),('pulse-motion',r),('pulse-response',d),('pulse-pairs',pairs)]:emit(f.replace('pulse',prefix)+'.csv',rows)
    gained=[x['tag'] for x in pairs if x['gain']];lost=[x['tag'] for x in pairs if x['loss']]
    decision=dict(gained=gained,lost=lost,advance_to_closed_loop=len(gained)>=2 and not lost,
        formal_scored=False,learning_updates=0,hardware_io=False,adopted=False)
    if exact:
        for tag in ('run1','run2','run3','run4'):
            a,b=[x for x in m['starts'] if x['tag'].startswith(tag)]
            assert a['physical']==b['physical'] and a['archive']==b['archive']
            for key in ('sub','ctrl'):
                left,right=[load(out/(prefix+'-'+tag+k+'.npz'),m['traces'][tag+k])[key][0,0] for k in 'ab']
                np.testing.assert_array_equal(left,right)
        decision['both_rounds']=decision['advance_to_closed_loop'] and read(out/'decision.json')['advance_to_closed_loop']
    if '--write' in sys.argv:(out/('exact-decision.json' if exact else 'decision.json')).write_bytes((json.dumps(decision,indent=2)+'\n').encode())
    assert read(out/('exact-decision.json' if exact else 'decision.json'))==decision
    print('Verified 32 replays and',len(r),'solves, including 16 single-value target changes;',decision)
