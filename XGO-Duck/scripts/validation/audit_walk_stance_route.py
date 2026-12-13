"""Side-by-side checks on recorded full-route turns. Command k acts on state k, read back at k+1."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,table
import numpy as np
out=ROOT/'records/reports/walk-stance-route'
base=ROOT/'records/evaluations'/out.name
def main():
    plan=read(base/'protocol.json')
    ids=plan['seven_command']['groups']['turn-left']
    assert [plan['walking']['joint_names'][i] for i in [3,12]]==['left_knee','right_knee']
    ledger=read(base/'collection.json') if (base/'collection.json').exists() else None
    summaries=[];seconds=[];contrast=[];poses={};caps=[]
    for role in ROLES:
        folder=base/role
        if not (folder/'trace-2101-2125.npz').exists():continue
        packet=np.load(folder/'first-target-1125.npz')
        selected=packet["mode"][ids]==2
        keys=('original_feet','joint_positions','angular_velocity','qpos','terminated')
        parts=[]
        files=sorted(folder.glob('trace-*.npz'))
        if ledger:
            branch=ledger['branches'][role]
            index={z['file']:z['sha256'] for z in branch['chunks']}
            assert len(index)==len(files)
            assert digest(folder/'hip.npz')==branch['hip_sha256']
            assert digest(folder/'yaw-limit.npz')==branch['turn_limit_sha256']
        for f in files:
            if int(f.stem[-4:])<=1125:continue
            if ledger:assert digest(f)==index[f.name]
            with np.load(f) as z:
                parts.append({key:z[key][z['control']>1125][:,ids] for key in keys})
        z={key:np.concatenate([p[key] for p in parts]) for key in keys}
        omega=z['angular_velocity'][:,:,2]
        feet=z['original_feet']
        q=z['joint_positions']
        assert omega.shape==(1000,128)
        if ledger:
            with np.load(folder/'yaw-limit.npz') as receipt:limit=receipt['data']
            assert limit.shape==(950,128,3)
            assert np.array_equal(limit[:,:,0]!=limit[:,:,1],limit[:,:,2].astype(bool))
            assert np.max(limit[:,selected,1])<=np.float32(.8)
            caps.append(dict(role=role,entered=selected.sum(),limited=limit[:,:,2].any(0).sum(),changes=limit[:,:,2].sum()))
        for j in np.flatnonzero(selected):
            w=ids[j]
            both=feet[:,j].all(1);swing=np.flatnonzero(~both)
            stats=dict(role=role,world=w,yaw=omega[:,j].mean(),yaw_1s=omega[:50,j].mean(),first_swing=(1125+int(swing[0])) if swing.size else '',
               both=both.sum(),left_knee=q[100:,j,3].mean(),right_knee=q[100:,j,12].mean(),terminated=int(z['terminated'][:,j].any()),limited=int(limit[:,j,2].sum()) if ledger else '')
            summaries.append(stats)
        if not selected[ids.index(325)]:continue
        # Fixed reference rule: pick the turn meeting the signed speed floor nearest the initial joint pose among other full-length turns.
        first=ids.index(325)
        good=selected&(omega.mean(0)>=.28)&~z["terminated"].any(0)
        good[first]=False
        dif=np.linalg.norm(packet['actor_input'][ids,6:20]-packet['actor_input'][325,6:20],axis=1)
        other=np.argmin(np.where(good,dif,np.inf));assert good[other]
        print(role,"reference",ids[other],float(dif[other]))
        for j in [first,other]:
            w=ids[j];poses[role+'-'+str(w)]=z['qpos'][:,j]
            for i in range(20):
                a=slice(50*i,50*i+50)
                seconds.append(dict(role=role,world=w,sec=i+1,yaw=omega[a,j].mean(),both=feet[a,j].all(1).sum(),left_knee=q[a,j,3].mean(),right_knee=q[a,j,12].mean()))
            for i in range(150):
                contrast.append(dict(role=role,world=w,k=1125+i,left=int(feet[i,j,0]),right=int(feet[i,j,1]),yaw=omega[i,j],
                    left_knee=q[i,j,3],right_knee=q[i,j,12],input_before=limit[i-50,j,0] if ledger and i>=50 else '',
                    input_after=limit[i-50,j,1] if ledger and i>=50 else ''))
    table(out/'left-turns.csv',summaries)
    if seconds:
        table(out/'turn-seconds.csv',seconds);table(out/'turn-start.csv',contrast)
        np.savez_compressed(out/'turn-poses.npz',**poses)
    if caps:table(out/'turn-limit.csv',caps)
if __name__=='__main__':main()
