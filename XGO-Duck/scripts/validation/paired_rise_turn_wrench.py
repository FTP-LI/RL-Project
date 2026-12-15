"""Place 297 records on the same clock without merging forces across arms."""
from force_rise_turn_wrench import *
local=out.parent/'rise-knee-phase'
meta=read(local/'receipt.json')
series=[];angles=[];clocks=[]
for r in ['alternate-a','alternate-b','phase-a','phase-b']:
    new=r in roles
    info=next(t for t in rows(out/'cases.csv') if t['world']=='297' and t['role']==r and t['series']==('observed' if new else 'local'))
    assert int(info['changed'])==1
    entry=int(info['entry'])
    if new:
        receipt=next(t for t in rows(out/'clock.csv') if t['world']=='297' and t['role']==r and t['series']=='observed')
        assert int(receipt['entry_clock'])==405
        with np.load(out/(r+'.npz')) as z:
            section={key:z[key][:,0] for key in ('q','v','count','contacts','constraint','com','normal')}
            k=z['control']
    else:
        if '--export' in sys.argv:
            f=old/('297-'+r+'-550.npz')
            with np.load(f) as z:
                sel=slice(0,215)
                values=dict(control=z['ticks'][50:265],q=z['sub'][50:265,:21],v=z['sub'][50:265,21:41],
                        count=z['count'][sel],contacts=z['contacts'][sel],constraint=z['constraint'][sel],com=z['com'][sel],normal=z['load_newton'][sel])
            pack('297-'+r,f,meta['arms']['297-'+r]['tail'],values)
        with np.load(out/('297-'+r+'.npz')) as z:
            section=dict(z)
            k=z['control']
        with np.load(local/'297.npz') as z:
            idx=meta['snapshots']['297']['order'].index(r)
            np.testing.assert_array_equal(section['q'][::5],z['q'][idx,13:56])
    force=solve(section);q=section['q'].astype(float);v=section['v'].astype(float)
    # Read spin at the beginning of the interval, followed by five 4 ms solved moments.
    spin=np.einsum('nij,nj->ni',rotation(q[:,3:7]),v[:,3:6])[:,2]
    for age in range(8,51):
        idx=np.flatnonzero(k==age+entry)
        assert len(idx)==5 and np.all(np.diff(idx)==1)
        row=dict(role=r,k=age+entry,age=age,hold=info['hold'],world_spin=spin[idx[0]],body_spin=v[idx[0],5])
        for foot in ['left','right']:
            normal=force[foot+'_N'][idx]
            row[foot+'_N']=normal.mean()
            for coord in ['x','y']:
                key=foot+'_'+coord+'_mm'
                row[key]=np.nansum(force[key][idx]*normal)/normal.sum() if normal.sum()>0 else None
            for key in ['_Nm','_centre_Nm','_couple_Nm']:
                row[foot+key]=force[foot+key][idx].mean()
        series.append(row)
check(out/'paired297.csv',series)
samples=[]
for key in list(series[0])[4:]:
    scale=.1 if 'spin' in key else .01 if key.endswith('_Nm') else .5 if key.endswith('_N') else 2.
    gaps=[]
    for age in range(8,51):
        sub=[r for r in series if r['age']==age]
        hits=[r[key] for r in sub if int(r['hold'])==150]
        fail,=[r[key] for r in sub if int(r['hold'])==0]
        assert len(hits)==3
        if None in [fail,*hits]:gaps.append(None);continue
        gaps.append(max(0,fail-max(hits))+min(0,fail-min(hits)))
    for factor in [.5,1.,2.]:
        when=None
        for j in range(len(gaps)-2):
            t=gaps[j:j+3]
            if None not in t and (min(t)>=scale*factor or max(t)<=-scale*factor):
                when=j;break
        samples.append(dict(metric=key,factor=factor,threshold=scale*factor,age=when+8 if when is not None else '',
            k_a=when+360 if when is not None else '',k_b=when+359 if when is not None else '',gap=gaps[when] if when is not None else ''))
check(out/'onsets297.csv',samples)
print('Verified',len(series),'matched 297 states and',len(samples),'separation tests')
