"""Audit each archived solve, the action entering each arm, and the original standing score."""
from core_rise_first_hundred import sha,checked,arrays,root,np,sys,json,csv,io
import core_rise_first_hundred as common
swap='--swap' in sys.argv
holdout='--holdout' in sys.argv
assert not (swap and holdout)
alternate=['baseline-a','probe-a','baseline-b','probe-b']
out=root/'records/reports'/('rise-second-spin' if holdout else 'rise-spin-order' if swap else 'rise-spin-steps')
raw=root/'records/evaluations'/out.name
cfg=json.loads((root/'configs/experiments'/(out.name.replace('-','_')+'.json')).read_bytes())
old=out.parent/'rise-second-knee'
for file in (old/'receipt.json',old/'677.npz'):
    assert sha(file)==cfg['sources'][file.relative_to(root).as_posix()]
receipt=json.loads((old/'receipt.json').read_bytes())
prior=arrays(old/'677.npz',receipt['traces']['677'])
order=[f'{i}-{role}' for i in [1,2] for role in cfg['order']]
loc=receipt['worlds'].index(677)
common.out=out
def export(key,arm):
    x=arrays(raw/(key+'.npz'),arm['sha256']);end=arrays(raw/(key+'-550.npz'),arm['tail'])
    np.testing.assert_array_equal(x['k'],np.arange(356,550))
    row={}
    for item in ('q','v','prev','head','feet','obs','loads','ages','policy','received','target','offset','motor'):
        row['start_'+item]=x[item][0]
        vals=x[item][:,loc]
        if item in end:vals=np.concatenate([vals,end[item][None,loc]])
        row[item]=vals
    row.update(sub=end['sub'],ticks=end['ticks'])
    return row
if '--export' in sys.argv:
    m=json.loads((raw/'results.json').read_bytes())
    entries=[export(t,m['arms'][t]) for t in order]
    np.savez_compressed(out/'677.npz',**{n:np.stack([u[n] for u in entries]) for n in entries[0]})
    m['trace']=sha(out/'677.npz')
    (out/'receipt.json').write_bytes((json.dumps(m,indent=2)+'\n').encode())
m=json.loads((out/'receipt.json').read_bytes())
z=arrays(out/'677.npz',m['trace'])
assert all(np.isfinite(v).all() for v in z.values())
assert m['branch']==receipt['branches']['677'] and m['window']==[356,425]
execution=cfg.get('execution',cfg['order'])
assert execution==(alternate if holdout else ['probe-a','baseline-a','baseline-b','probe-b'] if swap else receipt['order'])
assert execution==m.get('execution',m['order'])
assert m['seed']==1257 and m['groups']==2 and list(m['arms'])==[f'{i}-{r}' for i in [1,2] for r in execution]
assert m['simulated']==896 and m['worlds']==receipt['worlds'] and m['other_playback']==886
assert m['elapsed_controls']==1552 and m['physics_steps']==7760 and not m['learning_updates'] and not m['hardware_io']
assert z['sub'].shape==(8,350,159)
for key in ['q','v','prev','head','feet','obs','loads','ages','policy','received','target','offset']:
    np.testing.assert_array_equal(z['start_'+key],np.tile(prior['start_'+key],(2,)+(1,)*(z['start_'+key].ndim-1)),err_msg=key)
np.testing.assert_allclose(z['received'],z['target'],atol=2e-5,rtol=0)
np.testing.assert_allclose(z['prev'][:,1:],z['received'],atol=2e-5,rtol=0)
assert abs(z['received']-z['prev'][:,:-1]).max()<=.040002
assert (z['sub'][:,:,82:85]>=0).all()
# 21 positions and 20 velocities on each side of the 4ms solve.
# Columns 82:85 give normal forces divided by weight, then 3 groups of
# 20 generalized constraint forces, actuator forces and accelerations, and 14 torques.
def norm(w):return np.linalg.norm(w.astype(float),axis=-1)
def components(q,w):
    a,b,c,d=np.moveaxis(q[...,3:7].astype(float),-1,0)
    vert=np.stack((2*(b*d-a*c),2*(a*b+c*d),1-2*(b*b+c*c)),axis=-1)
    return (w*vert).sum(-1)/norm(vert)
def scores(q,v,feet):
    speed=norm(v[:,3:6])
    angle=np.degrees(np.arccos(np.clip(1-2*np.square(q[:,4:6].astype(float)).sum(1),-1,1)))
    lo,hi=common.limits.T;tol=np.deg2rad(2.)
    return dict(tilt=angle<=15.,rate=speed<=1.,height=abs(q[:,2]-.139158)<=.02,
           left=feet[:,0].astype(bool),right=feet[:,1].astype(bool),
           joints=((q[:,7:]>=lo-tol)&(q[:,7:]<=hi+tol)).all(1))
def verify():
    rows=[]
    for j,key in enumerate(order):
        ar=m['arms'][key]
        assert ar['restore']==m['branch']['proof'] and ar['unmodified_cmd']==receipt['arms']['677-'+key[2:]]['unmodified_cmd']
        assert ar['first']==356 and ar['entry']==355 and ar['last']==549
        tr=z['sub'][j];q=z['q'][j];v=z['v'][j]
        np.testing.assert_array_equal(z['ticks'][j],np.repeat(np.arange(356,426),5))
        np.testing.assert_array_equal(z['offset'][j],np.arange(1,195))
        np.testing.assert_array_equal(tr[::5,:21],q[:70])
        np.testing.assert_array_equal(tr[::5,21:41],v[:70])
        np.testing.assert_array_equal(tr[:-1,41:82],tr[1:,:41])
        np.testing.assert_array_equal(tr[4::5,41:62],q[1:71])
        np.testing.assert_array_equal(tr[4::5,62:82],v[1:71])
        # The observation reads a new forward() solution. Check the solved vertical force
        # against the generalized force from this very solve, not the later refresh.
        np.testing.assert_allclose(tr[:,82:85].astype(float).sum(1)*7.8263068741960105,
                                   tr[:,87],rtol=2e-6,atol=2e-6)
        np.testing.assert_array_equal(z['start_motor'][j,loc],tr[4,145:])
        np.testing.assert_array_equal(tr[4::5,145:],z['motor'][j,:70])
        diff=z['received'][j,0]-z['received'][0,0];expect=np.zeros(14)
        if 'probe' in key:expect[12]=-.004
        np.testing.assert_allclose(diff,expect,rtol=0,atol=2e-6)
        tests=scores(q,v,z['feet'][j]);flags=np.logical_and.reduce(list(tests.values()))[-150:]
        bad=np.flatnonzero(~flags)+401
        sp=components(q,v[:,3:6])
        rows.append(dict(arm=key,change=diff[12],stable=int(flags.sum()),first=int(bad[0]) if len(bad) else '',
             last=int(bad[-1]) if len(bad) else '',rate401=norm(v[45,3:6]),spin401=sp[45],
             rate402=norm(v[46,3:6]),spin402=sp[46],**{k:int((~test[-150:]).sum()) for k,test in tests.items()}))
    common.emit('scores',rows)
    print('Verified 8 restores, 1552 controls, 2800 connected solves and 1200 scoring ticks:',[r['stable'] for r in rows])
if __name__=='__main__':verify()
