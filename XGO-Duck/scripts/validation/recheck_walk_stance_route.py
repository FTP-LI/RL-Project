"""Replay the unmodified timely/terminal hold masks on each archived development prefix."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,table
import numpy as np
out=ROOT/"records/reports/walk-stance-route"

def main():
    nodes=read(ROOT/"project.json")['goal_execution']
    data=[];diff=[];samples={}
    for key in ("online_standing_transfer","walk_stance_route"):
        node=nodes[key]
        for name in ('protocol','collection','result'):assert digest(ROOT/node[name])==node[name+'_sha256']
        cfg,ledger,result=[read(ROOT/node[name]) for name in ('protocol','collection','result')]
        folder=ROOT/cfg['record']
        spec=cfg["environment"];c=spec["criteria"]
        low,high=np.array(spec["joint_limits"]).T
        tol=np.deg2rad(spec['applied_joint_limit_tolerance_deg'])
        assert digest(folder/'initial.npz')==ledger['initial_sha256'] and digest(folder/'release-poses.npz')==ledger['release_sha256']
        req=np.load(folder/'initial.npz')['requested_pose']
        poses=np.load(folder/'release-poses.npz')['poses']
        for role in ROLES:
            parts=[]
            for sub,item in (('shared',ledger['prefix']),(role,ledger['branches'][role])):
                for chunk in item['chunks']:
                    if chunk['first']>550:break
                    f=folder/sub/chunk['file'];assert digest(f)==chunk["sha256"]
                    with np.load(f) as z:
                        parts.append({k:z[k] for k in ('qpos','active','original_feet','quaternion','height','angular_velocity')})
            t={k:np.concatenate([v[k] for v in parts])[:550] for k in parts[0]}
            samples[key+str(ROLES.index(role))]=t['qpos'][:,439]
            samples[key+str(ROLES.index(role))+'-feet']=t['original_feet'][:,439]
            dt=c['step_dt']
            release,deadline,count=[round(c[name]/dt) for name in ('freeze_seconds','deadline_seconds','hold_seconds')]
            assert len(t['qpos'])==deadline+count==550
            joints=t["qpos"][...,ledger["qpos_joint_addresses"]]
            within=((joints>=low-tol)&(joints<=high+tol)).all(-1)
            quat=t['quaternion'].astype(np.float64)
            upright=1-2*(quat[...,1]**2+quat[...,2]**2)>=np.cos(np.deg2rad(c['tilt_max_deg']))
            height=abs(t['height']-c['nominal_height_m'])<=c['height_tolerance_m']
            gyro=np.linalg.norm(t['angular_velocity'],axis=-1)<=c['angular_speed_max_rad_s']
            feet=t['original_feet'].all(-1)
            stable=upright&height&gyro&feet&within&t['active']
            sums=np.pad(stable.cumsum(0),((1,0),(0,0)))
            windows=sums[count:]-sums[:-count]==count
            any_hold=windows[release:].any(0)
            good=any_hold&windows[-1]&np.isin(poses,list(spec['split']['groups']))
            for basis,groups in [('actual',poses),('requested',req)]:
                for n,r in result['results'][role]['getup'][basis].items():
                    assert (int(good[groups==n].sum()),int((groups==n).sum()))==(r['timely_holds'],r['episodes'])
            suffix=slice(-count,None)
            for w in range(896):
                data.append(dict(source=key,role=role,world=w,requested=req[w],actual=poses[w],hold=int(any_hold[w]),terminal=int(windows[-1,w]),passed=int(good[w]),
                    **{name:int((~v[suffix,w]).sum()) for name,v in [('tilt',upright),('height',height),('gyro',gyro),('feet',feet),('limits',within)]}))
            print(key,role,'supine',np.flatnonzero(~good&(req=='supine')),'439',req[439],poses[439],good[439])
            if role==ROLES[0]:
                sample=t["qpos"][:100].copy()
                if key=="online_standing_transfer":base=sample;base_poses=poses;initial=ledger['initial_sha256']
                else:
                    assert initial==ledger['initial_sha256']
                    print('pose changes',np.flatnonzero(poses!=base_poses))
                    for i in range(100):
                        v=abs(sample[i]-base[i]).max(1)
                        diff.append(dict(k=i+1,exact=int((v==0).sum()),over_1e6=int((v>1e-6).sum()),max_delta=v.max()))
    np.savez_compressed(out/'rise-439.npz',**samples)
    table(out/'rise.csv',data);table(out/'prefix.csv',diff)

if __name__=='__main__':main()
