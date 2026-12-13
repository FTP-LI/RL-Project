"""Check left-turn motion at fixed command entry. All motion data come from archived trials."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,table
import numpy as np
OUT=ROOT/'records/reports/turn-left-325'
def main():
    cfg=read(ROOT/'configs/experiments/walk_speed_retest.json')
    progress=read(OUT.parent/'walk-speed-retest/progress.json')
    plan=read(ROOT/'configs/experiments/walk_speed_route.json')
    ids=plan["seven_command"]["groups"]["turn-left"]
    role=ROLES[0];base=ROOT/"records/evaluations"/cfg["source"]/cfg["repetition"]/role
    assert 325 in ids
    fields=["angular_velocity","actor_axes","foot_positions","original_feet","actual_target","qpos","terminated"]
    traces={};outcomes=[];sec=[];signals=[];j=ids.index(325)
    for arm,meta in progress[role].items():
        f=base/arm
        assert digest(f/"result.json")==meta["sha256"]
        result=read(f/"result.json")
        assert result["snapshot_sha256"]==cfg["snapshots"][role]
        score=result['commands']['turn-left']['original_command_score']
        receipt=read(f/"receipt.json")
        parts=[]
        for k in range(1225,2126,100):
            name=f'trace-{k}.npz'
            assert digest(f/name)==receipt['files'][name]
            with np.load(f/name) as z:parts.append({key:z[key][:,ids] for key in fields})
        t={key:np.concatenate([p[key] for p in parts]) for key in fields}
        yaw=t["angular_velocity"][:,:,2];u=t["actor_axes"][:,:,2];feet=t["original_feet"]
        for v in score['episode_scores']:
            n=ids.index(v["world"])
            outcomes.append(dict(arm=arm,world=ids[n],success=int(v['success']),signed_speed=v['signed_speed'],yaw_error=v['yaw_error'],valid=v['valid_controls'],failed=" ".join(v['failed_checks']),zero_swing=int(feet[:,n].all(1).sum()),first_s=yaw[:50,n].mean(),last_s=yaw[-50:,n].mean(),mean_input=u[:,n].mean()))
        traces[arm]={key:t[key][:,j].copy() for key in fields}
        for i in range(20):
            r=slice(i*50,i*50+50)
            sec.append(dict(arm=arm,second=i+1,yaw=yaw[r,j].mean(),input=u[r,j].mean(),left_off=(~feet[r,j,0]).sum(),right_off=(~feet[r,j,1]).sum(),both=feet[r,j].all(1).sum()))
        for i in range(1000):
            signals.append(dict(arm=arm,k=1125+i,second=(i+1)*.02,input=u[i,j],yaw=yaw[i,j],left=int(feet[i,j,0]),right=int(feet[i,j,1]),left_z=t["foot_positions"][i,j,0,2],right_z=t["foot_positions"][i,j,1,2]))
        print(arm,np.round(yaw[:,j].reshape(20,50).mean(1),2))
    table(OUT/"outcomes.csv",outcomes);table(OUT/"seconds.csv",sec);table(OUT/"signals.csv",signals)
    np.savez_compressed(OUT/'trace.npz',**{a+'/'+k:v for a,z in traces.items() for k,v in z.items()})
if __name__=='__main__':main()
