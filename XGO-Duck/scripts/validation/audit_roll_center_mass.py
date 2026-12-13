"""Audit restored states, the injected velocity, supply and both sole coefficients."""
from analyze_walk_speed_tracking import ROOT,read,table,digest,dump
import numpy as np
OUT=ROOT/'records/reports/roll-center-mass'
RAW=ROOT/'records/evaluations'/OUT.name
def main():
    plan=read(ROOT/'records/evaluations/online-standing-transfer/protocol.json')
    cfg=read(ROOT/'configs/experiments/roll_center_mass.json')
    names={i:n for n,ids in plan['seven_command']['groups'].items() for i in ids}
    init=dict(np.load(RAW/'prefix.npz'));mask=init['eligible'];entry=init['entry']
    original=read(RAW/'fork.json')
    assert original['physical']['counters']==[608,3040] and mask.sum()>=812 and mask.sum()>=.95*entry.sum()
    assert (mask<=entry).all()
    w,x,y,z=init['heading'].astype(float).T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    rows=[];summary=[];tape=[];details=[];records={};shots={};start={};curves=[]
    for tag in cfg['arms']:
        wd=RAW/tag;r=read(wd/'receipt.json')
        for f in wd.rglob('*.npz'):assert digest(f)==r['files'][f.name]
        records[tag]=r
        assert r['snapshot']==original
        t=dict(np.load(wd/'response.npz'));first=dict(np.load(wd/'first.npz'));a=dict(np.load(wd/'mass.npz'))
        for field in ['actor','raw','prior']:np.testing.assert_array_equal(first[field],start.setdefault(field,first[field]))
        initial=init['qvel']
        np.testing.assert_array_equal(first['velocity'],initial)
        before=a['initial'].reshape(896,17)
        after=a['measured'].reshape(896,17)
        total=before.sum(1)
        ideal=total*(.05 if tag=='payload' else 0.)
        expected=before.copy();expected[:,2]+=ideal
        np.testing.assert_allclose(after,expected,atol=2e-7,rtol=0.)
        np.testing.assert_allclose(a['total'],total+ideal,atol=2e-6,rtol=0.)
        np.testing.assert_array_equal(a['inertia'],start.setdefault('inertia',a['inertia']))
        diff=float(abs(a['inverse']-start.setdefault('inverse',a['inverse'])).max())
        assert (diff>1e-5)==(tag=='payload')
        details.append(dict(arm=tag,total_before=float(total[0]),trunk_before=float(before[0,2]),trunk_after=float(after[0,2]),
            total_after=float(a['total'][0]),added=float(a['added']),inertia_delta=0.,inverse_delta=diff))
        complete=r['status']=='complete'
        np.testing.assert_array_equal(t['k'],np.arange(609,609+len(t['k'])))
        assert t['depth'][:,entry].max()<=.005
        guard=[];peak=t['depth'][:,entry].max()*1000
        if complete:
            assert t['k'][-1]==815 and r['solver']==2590
        else:
            path,=(wd/'protected').glob('head-protection*.npz')
            with np.load(path) as f:
                guard=list(map(int,f['world']))
                assert int(f['control'])==int(t['k'][-1])+1 and f['head_penetration_m'].max()>.005
                peak=1000*f['head_penetration_m'].max()
        shots[tag]=t['qpos'][:,[77,196,775,782,750]]
        done=t['early'][-1]&entry;held=(t['landing'][-1]>=0)&entry
        assert (held<=done).all()
        for i in range(896):
            rows.append(dict(arm=tag,world=i,command=names[i],entry=int(entry[i]),eligible=int(mask[i]),exposed=int(tag=='payload'),
                angle=int(done[i]) if complete else '',hold=int(held[i]) if complete else '',first_hold=int(t['landing'][-1,i]) if complete else ''))
        for j,k in enumerate(t['k']):
            curves.append(dict(arm=tag,k=k,head_depth_mm=1000*t['depth'][j,entry].max(),both=int(t['feet'][j,entry].all(1).sum()),
                angle=int(t['early'][j,entry].sum()),hold=int((t['landing'][j,entry]>=0).sum()),vin_med=np.median(t['supply'][j,entry])))
        summary.append(dict(arm=tag,added=float(a['added']),entered=entry.sum(),finished=int(complete),
            last=t['k'][-1],guarded=' '.join(map(str,guard)),peak_depth_mm=peak,median_v=np.median(t['supply'][:,entry]),
            angle=done.sum() if complete else '',hold=held.sum() if complete else ''))
        print(summary[-1])
        for name,ids in plan['seven_command']['groups'].items():
            tape.append(dict(arm=tag,command=name,entered=entry[ids].sum(),angle=done[ids].sum() if complete else '',hold=held[ids].sum() if complete else ''))
    for name,x in [('mass',details),('worlds',rows),('summary',summary),('groups',tape),('curves',curves)]:table(OUT/(name+'.csv'),x)
    dump(OUT/'evidence.json',records)
    np.savez_compressed(OUT/'poses.npz',**shots)
if __name__=='__main__':main()
