"""Check the switch against all previous traces and one controlled threshold crossing."""
from inspect_switch_rise_switch_response import d,meta,np,emit,selective
from filter_rise_switch_response import gradual,margin
checks=[]
for mode in [(1,0),(1,1)]:
    for h in [-1e-5,0,1e-5,.03,.06,.10]:
        hist=np.zeros((3,61))
        hist[:,1]=[.2,.32+h,.6]
        hist[:,3]=.2;hist[:,5]=-.98
        x,on,g=gradual(hist,[mode]*3)
        assert abs(g-np.clip(h/.06,0,1))<1e-12
        if h<=0:assert np.max(abs(x-hist[-1]))<1e-12
for j,label in enumerate(meta['order']):
    for i,w in enumerate(meta['worlds']):
        total=partial=0;high=0.
        for n in range(4,201):
            seq=d['obs'][j,n-2:n+1,i];ages=d['ages'][j,n-2:n+1,i]
            old=seq[-1]
            full,enabled=selective(seq,ages)
            x,on,gain=gradual(seq,ages)
            assert 0<=gain<=1 and np.isfinite(x).all()
            if not enabled or margin(seq)<=0:
                assert not on
                np.testing.assert_array_equal(x,old)
            if enabled and margin(seq)>=.06:np.testing.assert_array_equal(x,full)
            np.testing.assert_array_equal(x[6:],old[6:])
            if ages[-1,1]==0:np.testing.assert_array_equal(x[3:6],old[3:6])
            if d['offset'][j,n,i]<3:continue
            if on:
                total+=1
                if gain<1:partial+=1
                high=max(high,float(np.linalg.norm(x[:3]-old[:3])))
        checks.append(dict(role=label,world=w,activated=total,partial=partial,peak=high))
emit('preflight.csv',checks)
print('Verified 12 switch boundary cases and',len(checks)*197,'archived histories')
