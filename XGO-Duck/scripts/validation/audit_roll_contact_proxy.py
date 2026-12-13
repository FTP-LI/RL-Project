"""Counterfactual trigger check, using archived trajectories only. No controller changes."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,table,digest
from trigger_walk_stance_route import trigger
import numpy as np
OUT=ROOT/'records/reports/roll-contact-proxy'
def main():
    result=[];traces=[];cases=[]
    for role in ROLES:
        stage=OUT.parent/'roll-stance-amplitude'
        if role==ROLES[1]:stage=stage/role
        meta=read(stage/'decision.json')
        assert meta['passed']
        for arm in ('candidate-a','candidate-b'):
            base=ROOT/"records/evaluations/roll-stance-amplitude"/arm/role/"entry"
            for n in ('window.npz','landing.npz','hip.npz'):
                assert digest(base/n)==meta["proof"][arm][n]
            entered=np.load(base/'landing.npz')['entry']
            truth=np.load(base/'hip.npz')['onset']
            with np.load(base/'window.npz') as t:
                mask=(t["k"]>=650)&(t["k"]<660)
                qq=t["qpos"][mask,:,3:7]
                speed=t["angular_velocity"][mask,:,1]
                feet=t["foot_contact"][mask]
                support=np.full(896,-1);imu=support.copy()
                for i,k in enumerate(t["k"][mask]):
                    trigger(support,k,qq[i],feet[i],speed[i],entered)
                    trigger(imu,k,qq[i],np.ones_like(feet[i]),speed[i],entered)
                    for w in (196,628,625,93):
                        cases.append(dict(role=role,arm=arm,world=w,k=k,left=int(feet[i,w,0]),right=int(feet[i,w,1]),
                            tilt_deg=np.degrees(np.arccos(np.clip(1-2*(qq[i,w,1]**2+qq[i,w,2]**2),-1,1))),pitch_rad_s=speed[i,w],
                            contact_event=int(support[w]==k),imu_event=int(imu[w]==k)))
                np.testing.assert_array_equal(truth,support)
                ids=np.flatnonzero(entered)
                assert np.all((650<=imu[ids])&(imu[ids]<=truth[ids]))
                first=feet[imu[ids]-650,ids]
                for w,(left,right) in zip(ids,first):
                    traces.append(dict(role=role,arm=arm,world=w,contact=truth[w],imu=imu[w],early=truth[w]-imu[w],left=int(left),right=int(right),amplitude_changed=int((imu[w]==650)!=(truth[w]==650))))
                diff=truth[ids]-imu[ids]
                assert np.array_equal(diff>0,~first.all(axis=1))
                row=dict(role=role,arm=arm,n=len(ids),exact=(diff==0).sum(),early=(diff>0).sum(),late=(diff<0).sum(),
                    max_early_ms=20*diff.max(),amplitude_changed=((imu[ids]==650)&(truth[ids]>650)).sum(),
                    zero_feet=(~first.any(axis=1)).sum(),one_foot=(first.sum(axis=1)==1).sum())
                print(*row.values())
                result.append(row)
    table(OUT/'cases.csv',cases);table(OUT/'worlds.csv',traces);table(OUT/'summary.csv',result)
if __name__=='__main__':main()
