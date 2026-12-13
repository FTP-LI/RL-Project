"""Read delivered observations, distinguish incomplete guarded prefixes from complete admissions."""
from pathlib import Path
import numpy as np
from analyze_walk_speed_tracking import ROOT,read,digest,table,dump,ROLES
OUT=ROOT/'records/reports/roll-velocity-delay'
RAW=ROOT/'records/evaluations'/OUT.name
CFG=read(ROOT/'configs/experiments/roll_velocity_delay.json')
PLAN=read(ROOT/'records/evaluations/online-standing-transfer/protocol.json')
def main():
    summary=[];groups=[];events=[];packet=[];cases=[];proof={};clips={}
    for role in ROLES:
        if not (RAW/'baseline-a'/role/'entry').exists():continue
        origin={};marks={}
        for arm in CFG['arms']:
            folder=RAW/arm/role/'entry'
            rec=folder/'receipt.json'
            finished=rec.exists()
            if finished:
                data=read(rec)
                assert data['source']==CFG['snapshots'][role]
                for f,h in data['files'].items():assert digest(folder/f)==h
            else:
                guard,=(folder/'protected').glob('head-protection-*.npz')
                with np.load(guard) as z:
                    assert z['limit_m']==.005
                    for w,v in zip(z['world'],z['head_penetration_m']):
                        assert v>.005
                        events.append(dict(role=role,arm=arm,k=int(z['control']),world=w,depth_mm=1000*v))
            t=dict(np.load(folder/'observations.npz'));p=dict(np.load(folder/'packets.npz'))
            label=role+'_'+arm
            clips[label]=t['poses']
            proof[label]=dict(snapshot=CFG['snapshots'][role],observations=digest(folder/'observations.npz'),packets=digest(folder/'packets.npz'),finished=finished)
            for k in [600,601]:
                inp=dict(np.load(folder/f'input-{k}.npz'))
                for key,value in inp.items():
                    if k==600:np.testing.assert_array_equal(value,origin.setdefault(key,value))
            np.testing.assert_array_equal(p['k'],np.arange(600,600+len(p['k'])))
            np.testing.assert_array_equal(t['k'],np.arange(601,601+len(t['k'])))
            start=p['active'][0];n=int(start.sum())
            desired=p['fresh'].copy()
            if arm=='extra':desired[1:]=p['fresh'][:-1]
            np.testing.assert_allclose(p['actor'][p['active']],desired[p['active']],atol=1e-6,rtol=0)
            delta=np.abs(desired-p['fresh']).max(-1)
            np.testing.assert_array_equal(p['change'],delta)
            assert (delta[1,start]>0).all() if arm=='extra' else not delta.any()
            if finished:
                assert t['k'][-1]==1125 and p['k'][-1]==1099
                entry=read(folder/'entry-file.json')
                ready=np.load(folder/'boundary.npz')['ready']
                for name,ids in PLAN['seven_command']['groups'].items():
                    assert int(ready[ids].sum())==entry['admission'][name]
                    groups.append(dict(role=role,arm=arm,command=name,assigned=len(ids),admitted=int(ready[ids].sum())))
                marks[arm]=(int(ready.sum()),entry['admission'],entry['roll_complete'])
            assert t['depth'][:,start].max()<=.005
            for j,k in enumerate(p['k']):
                a=p['active'][j]
                if not a.any():continue
                packet.append(dict(role=role,arm=arm,k=k,active=a.sum(),changed=(delta[j,a]>0).sum(),
                    max_change=delta[j,a].max(),mean_change=np.abs(p['actor'][j,a]-p['fresh'][j,a]).mean(),
                    v196_in=p['fresh'][j,196,2],v196_sent=p['actor'][j,196,2],active196=int(a[196])))
            for j,k in enumerate(t['k']):
                cases.append(dict(role=role,arm=arm,k=k,peak_depth_mm=1000*t['depth'][j,start].max(),
                    feet=t['feet'][j,start].all(1).sum(),gyro_p95=np.percentile(np.linalg.norm(t['gyro'][j,start],axis=1),95),
                    angle_ok=(t['early'][j]&start).sum(),held=((t['landing'][j]>=0)&start).sum()))
            summary.append(dict(role=role,arm=arm,entered=n,last=int(t['k'][-1]),finished=int(finished),
                roll_complete=entry['roll_complete'] if finished else '',ready=int(ready.sum()) if finished else '',
                eligible=entry['eligible'] if finished else '',max_delta601=delta[1,start].max()))
            print(summary[-1])
        if 'extra' in marks:
            a,b,x=[marks[arm] for arm in CFG['arms']]
            proof[role+'_extended']=x[0]>=max(a[0],b[0]) and x[2]>=812 and all(x[1][name]>=max(122,a[1][name],b[1][name]) for name in x[1])
        else:proof[role+'_extended']=False
    for name,items in [('summary',summary),('admission',groups),('packets',packet),('timing',cases),('protected',events)]:
        if items:table(OUT/(name+'.csv'),items)
    np.savez_compressed(OUT/'views.npz',**clips)
    dump(OUT/'evidence.json',proof)
    print('protected',events[:10],proof['selected-first_extended'])
if __name__=='__main__':main()
