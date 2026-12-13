"""Archive actual command receipt, contacts and group scores for the two yaw-limit durations."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,table
import numpy as np
out=ROOT/'records/reports/turn-left-instant'
other=out.parent/'turn-left-325'
raw=ROOT/'records/evaluations/roll-stance-amplitude/candidate-a'
def main():
    t=dict(np.load(other/'trace.npz'))
    combined={};scores=[];views=[];switches=[];vel=[]
    for role in ROLES:
        for name in ("original-a","original-b","forward-0135","lateral-028","combined","turn-cap","instant-cap"):
            folder=raw/role/name
            if not (folder/"result.json").exists():continue
            record=read(folder/'result.json')
            if name in ('turn-cap','instant-cap'):
                path=other if name=="turn-cap" else out
                if not (path/"cap-progress.json").exists():continue
                state=read(path/"cap-progress.json")
                if role not in state:continue
                proof=state[role]
                with np.load(path/(role+'.npz')) as p:
                    ids=p['ids'];actual=p['actual'];request=p['request']
                changed=(actual!=request)
                assert list(ids[changed.any(0)])==proof["affected"]
                for i,w in enumerate(ids):
                    ix=np.flatnonzero(changed[:,i])
                    if len(ix) or w==325:switches.append(dict(role=role,arm=name,world=w,changes=len(ix),first=1175+int(ix[0]) if len(ix) else ""))
            else:proof=read(out.parent/"walk-speed-retest/decision.json")["results"][role][name]
            assert digest(folder/'result.json')==proof['sha256']
            v=next((z for z in record['commands']['turn-left']['original_command_score']['episode_scores'] if z["world"]==325),None)
            scores.append(dict(role=role,arm=name,complete=record["complete"],functional=int(record["passed"]),**{k:r["complete"] for k,r in record["commands"].items()},valid=v['valid_controls'] if v else "",success=int(v['success']) if v else "",yaw_speed=v['signed_speed'] if v else "",yaw_error=v['yaw_error'] if v else ""))
            for key in ('forward','strafe-left','strafe-right'):
                vals=record['commands'][key]
                vel.append(dict(role=role,arm=name,command=key,full_mae=vals['full_mae'],steady_mae=vals['steady_mae']))
            if role!=ROLES[0]:continue
            keys=('qpos','original_feet','actor_axes','angular_velocity','actual_target')
            if name in ('turn-cap','instant-cap'):
                pieces=[]
                receipt=read(folder/'receipt.json')
                for file in sorted(folder.glob('trace-*.npz')):
                    assert digest(file)==receipt['files'][file.name]
                    with np.load(file) as z:pieces.append({key:z[key][:,325] for key in keys})
                for key in keys:t[name+'/'+key]=np.concatenate([v[key] for v in pieces])
                idx=int(np.flatnonzero(ids==325)[0])
            for key in keys:combined[name+'/'+key]=t[name+'/'+key]
            for i in range(1000):
                a=t[name+'/actor_axes'][i,2]
                before=request[i-50,idx] if i>=50 and name in ('turn-cap','instant-cap') else a
                left,right=t[name+'/original_feet'][i]
                views.append(dict(arm=name,k=1125+i,request=before,actual=a,left=int(left),right=int(right),yaw=t[name+'/angular_velocity'][i,2]))
    table(out/'scores.csv',scores);table(out/'signals.csv',views);table(out/'changes.csv',switches);table(out/'errors.csv',vel)
    if not (out/'comparison.npz').exists() or not (out/'clip.json').exists():np.savez_compressed(out/'comparison.npz',**combined)
    else:
        with np.load(out/'comparison.npz') as original:
            for key,value in combined.items():np.testing.assert_array_equal(original[key],value)
    print(len(scores),'branches',len(views),'frames')
if __name__=='__main__':main()
