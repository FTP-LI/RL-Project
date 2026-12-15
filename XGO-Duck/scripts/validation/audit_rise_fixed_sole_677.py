"""Verify target sources and paired replays without loading a simulator or deserializing snapshots."""
from sole_rise_fixed_sole_677 import out,past,base,read,sha,emit,sample,np,sys
import json
raw=base/'records/evaluations'/out.name
old=read(past/'receipt.json')
spec=read(base/'configs/experiments/rise_fixed_sole_677.json')
def load(f,h):
    assert sha(f)==h,f
    with np.load(f) as a:return dict(a)
def export(meta,t):
    loc=meta['worlds'].index(677)
    arr=[]
    for arm in meta['order']:
        key=t+'-'+arm;b=meta['arms'][key]
        p=load(raw/(key+'.npz'),b['sha256'])
        a=load(raw/(key+'-solves.npz'),b['tail'])
        np.testing.assert_array_equal(p['k'],np.arange(363,387))
        z={k:a[k] for k in ['sub','ticks','ctrl','post','contacts','com','count','constraint','load_newton']}
        for k in ('target','received'):z[k]=p[k]
        for k in ('q','v','prev','feet','loads'):
            z[k]=np.concatenate([p[k],a[k][None]])[:,loc]
        arr.append(z)
    length=max(x['contacts'].shape[1] for x in arr)
    for x in arr:
        x['contacts']=np.pad(x['contacts'],((0,0),(0,length-x['contacts'].shape[1]),(0,0)))
    return {k:np.stack([z[k] for z in arr]) for k in arr[0]}
def verify(meta,t,z):
    loc=meta['worlds'].index(677)
    assert meta['worlds']==old['worlds'] and meta['order']==['a1','b1','b2','a2']
    source=load(past/(t+'.npz'),old['traces'][t])
    origin,=[x for x in meta['starts'] if x['tag']==t]
    prior,=[x for x in old['starts'] if x['tag']==t]
    assert origin['original']==prior['physical']
    assert origin['physical']['counters']==[363,1815]
    assert origin['same']==(origin['physical']==origin['original'])
    assert all(np.isfinite(x).all() for x in z.values())
    for k,metric in [('q','dq_max'),('v','dv_max')]:
        assert float(abs(z[k][0,0]-source[k][0,16]).max())==origin[metric]
    for k in ('q','v','prev','feet'):
        np.testing.assert_array_equal(z[k][:,0],np.stack([z[k][0,0]]*4))
    for k in ('target','received'):
        other=np.delete(z[k],loc,axis=2)
        np.testing.assert_array_equal(other,np.repeat(other[:1],4,0))
        for i,h in enumerate([0,3,3,0]):
            np.testing.assert_array_equal(z[k][i,:,loc],source[k][h,16:40])
    assert np.max(abs(z['target'][:,:,loc]-z['prev'][:,:-1]))<=.040002
    np.testing.assert_allclose(z['target'],z['received'],atol=2e-5,rtol=0)
    assert z['sub'].shape==(4,120,41) and z['post'].shape==(4,120,81)
    np.testing.assert_array_equal(z['sub'][:,:,0:41][:,1:],z['post'][:,:-1,:41])
    np.testing.assert_array_equal(z['sub'][:,::5,:21],z['q'][:,:-1])
    np.testing.assert_array_equal(z['sub'][:,::5,21:41],z['v'][:,:-1])
    np.testing.assert_array_equal(z['post'][:,4::5,:21],z['q'][:,1:])
    np.testing.assert_array_equal(z['post'][:,4::5,21:41],z['v'][:,1:])
    allrows=[];curves=[];events=[]
    for j,role in enumerate(meta['order']):
        rec=meta['arms'][t+'-'+role]
        assert rec['physical']==origin['physical']
        allrows.append(sample(z,j,t,role))
    for a,b in [(0,3),(1,2),(0,1),(3,2)]:
        tag=meta['order'][a]+'-'+meta['order'][b]
        if a+b==3:
            for k in ('received','target'):np.testing.assert_array_equal(z[k][a],z[k][b])
            assert meta['arms'][t+'-'+meta['order'][a]]['batch']==meta['arms'][t+'-'+meta['order'][b]]['batch']
        def maxgap(x):return np.max(abs(x[a].astype(float)-x[b]),axis=1)
        def ms(mask):
            idx=np.flatnonzero(mask)
            return 4*int(idx[0]) if len(idx) else ''
        left=z['load_newton'][:,:,2]
        diff=maxgap(z['received'][:,:,loc]).repeat(5)
        ctrl=maxgap(z['ctrl'][:,:,:14])
        warm=maxgap(z['ctrl'][:,:,14:])
        rate=np.linalg.norm(z['sub'][a,:,24:27].astype(float)-z['sub'][b,:,24:27],axis=1)
        low=np.array([[x['low_um'] for x in side] for side in allrows])
        pts=np.array([[x['points'] for x in side] for side in allrows])
        events.append(dict(tag=t,pair=tag,first_target_ms=ms(diff>0),first_ctrl_ms=ms(ctrl>0),first_warm_ms=ms(warm>0),
            first_point_count_ms=ms(pts[a]!=pts[b]),first_left_1N_ms=ms(abs(left[a]-left[b])>=1),
            first_speed_ms=ms(rate>=.1),first_zero_difference_ms=ms((left[a]==0)!=(left[b]==0)),
            first_gap_1um_ms=ms(abs(low[a]-low[b])>=1),
            force60_a=left[a,15],force60_b=left[b,15],low60_a=low[a,15],low60_b=low[b,15],
            rate64=rate[16],rate80=rate[20],rate476=rate[-1]))
        for i in range(21):
            curves.append(dict(tag=t,pair=tag,ms=i*4,received_urad=diff[i]*1e6,
                max_ctrl_diff=ctrl[i],warm_diff=warm[i],left_diff_N=abs(float(left[a,i])-left[b,i]),rate_diff=rate[i],
                low_diff_um=abs(low[a,i]-low[b,i])))
    return [x for side in allrows for x in side],curves,events
if __name__=='__main__':
    writing='--export' in sys.argv
    if writing:
        meta=read(raw/'results.json');meta['traces']={}
        for t in spec['tags']:
            f=out/(t+'.npz')
            np.savez_compressed(f,**export(meta,t))
            meta['traces'][t]=sha(f)
        (out/'receipt.json').write_bytes((json.dumps(meta,indent=2)+'\n').encode())
        sys.argv.append('--write')
    meta=read(out/'receipt.json')
    assert (meta['elapsed_controls'],meta['physics_steps'],meta['hardware_io'],meta['learning_updates'])==(448,2240,False,0)
    allrows=[];allpairs=[];summary=[]
    for t in spec['tags']:
        rows,curves,events=verify(meta,t,load(out/(t+'.npz'),meta['traces'][t]))
        allrows+=rows;allpairs+=curves;summary+=events
    assert len(allrows)==1920 and len(summary)==16
    emit('fixed.csv',allrows);emit('differences.csv',allpairs);emit('pairs.csv',summary)
    print('Verified 16 arms, 1920 solves, 8 identical-batch pairs and 8 switched-target pairs; native:', '--native' in sys.argv)
