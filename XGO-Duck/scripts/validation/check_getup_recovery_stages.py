"""Separate transient foot support, upright posture and the archived three-second hold."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from analyze_getup_release_turn import ROOT,read,sha


def intervals(mask,edges):
    changes=np.diff(np.r_[0,mask.astype(int),0])
    return [(int(edges[a]),int(edges[b])) for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1))]


def maximum(spans):
    return max((b-a for a,b in spans),default=0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    node=read(ROOT/'project.json')['goal_execution']['getup_left_impact_observer_retry']
    path=ROOT/node['collection']
    assert sha(path)==node['collection_sha256'] and sha(ROOT/node['result'])==node['result_sha256']
    coll=read(path);score=read(ROOT/node['result']);folder=path.parent
    spec=read(folder/'protocol.json');criteria=spec['environment']['criteria']
    release,stand,end=spec['sequence']['boundary_controls']
    assert (release,stand,end)==(100,550,600)
    limits=np.array(spec['environment']['joint_limits'])
    tol=np.deg2rad(spec['environment']['applied_joint_limit_tolerance_deg'])
    fields=['control','height','quaternion','angular_velocity','original_feet','head_contact','qpos','active','mode','roll_phase']
    detail=[];series=[];proof={};crossings=[];cohorts=[]
    for role,branch in coll['branches'].items():
        arrays={k:[] for k in fields}
        for chunk in branch['chunks']:
            src=folder/role/chunk['file'];assert sha(src)==chunk['sha256']
            with np.load(src) as z:
                for k in fields:
                    arrays[k].append(z[k])
        tr={k:np.concatenate(v) for k,v in arrays.items()}
        np.testing.assert_array_equal(tr['control'],np.arange(101,601))
        q=tr['quaternion'].astype(float)
        up=1-2*(q[:,:,1]**2+q[:,:,2]**2)
        tilt=np.rad2deg(np.arccos(np.clip(up,-1,1)))
        angle_ok=up>=np.cos(np.deg2rad(criteria['tilt_max_deg']))
        height_ok=abs(tr['height']-criteria['nominal_height_m'])<=criteria['height_tolerance_m']
        speed_ok=np.linalg.norm(tr['angular_velocity'],axis=-1)<=criteria['angular_speed_max_rad_s']
        joints=tr['qpos'][:,:,coll['qpos_joint_addresses']]
        joint_ok=((joints>=limits[:,0]-tol)&(joints<=limits[:,1]+tol)).all(axis=-1)
        both=tr['original_feet'].all(axis=2)
        stable=angle_ok & height_ok & speed_ok & joint_ok & both & tr['active']
        horizon=stand-release
        hold=round(criteria['hold_seconds']/criteria['step_dt'])
        cum=np.r_[np.zeros((1,stable.shape[1]),int),np.cumsum(stable[:horizon],axis=0)]
        timely=(cum[hold:]-cum[:-hold]==hold).any(axis=0)
        terminal=stable[horizon-hold:horizon].all(axis=0)
        dwell=spec['sequence']['controller']['standing_dwell_controls']
        ready=(height_ok[-dwell:] & angle_ok[-dwell:] & speed_ok[-dwell:] & both[-dwell:] & joint_ok[-dwell:] & (tr['mode'][-dwell:]==1)).all(axis=0)
        pose=np.load(folder/role/'release-poses.npz')['poses']
        valid=timely & terminal & np.isin(pose,list(spec['environment']['split']['groups']))
        entered=valid & ready & (tr['roll_phase'][-1]==1)
        assert entered.sum()==score['roles'][role]['entered']
        with np.load(folder/'initial.npz') as initial:
            requested=initial['requested_pose']
        for basis,labels in [('actual',pose),('requested',requested)]:
            for name,metrics in score['roles'][role]['poses'][basis].items():
                selected=(labels==name)
                assert int(selected.sum())==metrics['episodes']
                assert int((valid&selected).sum())==metrics['timely_holds']
        expected=set(score['roles'][role]['focus'])
        assert set(w for w in node['worlds'] if entered[w])==expected
        # Align in posture: estimate closing speed over the preceding 40 ms (positive toward upright).
        cross=(tilt[:horizon]<=35)
        first=cross.argmax(axis=0)
        valid_cross=cross.any(axis=0)&(first>=2)
        world_index=np.arange(len(first))
        rate=(tilt[np.maximum(first-2,0),world_index]-tilt[first,world_index])/.04
        for land_pose in ('supine','right-side'):
            for passed in (False,True):
                cohort=(pose==land_pose)&(entered==passed)
                available=cohort&valid_cross
                quant=np.quantile(rate[available],[.1,.5,.9]).tolist() if available.any() else [None]*3
                cohorts.append(dict(branch=role,pose=land_pose,entered=int(passed),count=int(cohort.sum()),
                    crossed35=int(available.sum()),p10_deg_s=quant[0],median_deg_s=quant[1],p90_deg_s=quant[2]))
        for w in [*node['worlds'],798,344]:
            k=first[w]
            if valid_cross[w]:
                crossings.append(dict(branch=role,scene=w,pose=pose[w],first35_ms=(k+1)*20,
                    tilt_deg=tilt[k,w],closing_40ms_deg_s=rate[w],
                    next_80ms_gain_deg=tilt[k,w]-tilt[min(k+4,horizon-1),w],cross15=int(angle_ok[:horizon,w].any())))
        native=folder/role/'native-load-torque.npz';assert sha(native)==branch['native_sha256']
        with np.load(native) as z:
            ids=z['worlds'];dt=z['dt'];loads=z['load_bw']
            assert z['control'][0]==100
        edges=np.rint(1000*np.r_[0,np.cumsum(dt,dtype=float)]).astype(int)
        assert (np.diff(edges)>0).all()
        control_edges=np.arange(horizon+1)*20
        for i,w in enumerate(ids):
            h,l,r=loads[:,i,1:].T
            bilateral=(l>=.1)&(r>=.1)
            unloaded=h<.01
            supported=intervals(bilateral,edges)
            free=intervals(bilateral & unloaded,edges)
            free20=next(((a,b) for a,b in free if b-a>=20),None)
            # Positive load after a confirmed head-free support interval, within native recording.
            reloaded=next((int(edges[j+1]) for j in np.flatnonzero(h>=.1) if free20 and edges[j]>=free20[1]),None)
            upright=intervals(angle_ok[:horizon,w],control_edges)
            stable_windows=intervals(stable[:horizon,w],control_edges)
            row=dict(branch=role,scene=int(w),fixed=int(w in node['worlds']),pose=pose[w],native_window_ms=edges[-1],
                     bilateral_max_ms=maximum(supported),head_free_bilateral_max_ms=maximum(free),
                     head_free_bilateral20_start_ms=free20[0] if free20 else None,head_reload_ms=reloaded,
                     min_tilt_deg=tilt[:horizon,w].min(),upright_max_ms=maximum(upright),stable_max_ms=maximum(stable_windows),
                     timely_hold=int(timely[w]),terminal_hold=int(terminal[w]),standing_dwell=int(ready[w]),entered=int(entered[w]))
            detail.append(row)
            if w in node['worlds'] or w in (798,344):
                for k in range(horizon):
                    series.append((role,w,control_edges[k+1],round(float(tilt[k,w]),3),round(float(tr['height'][k,w]),5),
                                   int(both[k,w]),int(tr['head_contact'][k,w]),int(stable[k,w])))
        proof[role]=dict(entered=int(entered.sum()),native_sha256=sha(native),fixed_focus=sorted(expected))
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'stages.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
    for filename,table in [('crossings',crossings),('cohorts',cohorts)]:
        with (args.out/(filename+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    with (args.out/'timeline.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('branch','scene','release_ms','tilt_deg','height_m','both_contact','head_contact','stable'));w.writerows(series)
    (args.out/'verified.json').write_text(json.dumps(proof,indent=2))

if __name__=='__main__':
    main()
