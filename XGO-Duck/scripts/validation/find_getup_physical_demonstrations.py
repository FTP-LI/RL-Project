"""Find successful simulated rises near failed poses, excluding all eight target scenes from the library."""
import csv
import json
from pathlib import Path
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows

FIXED=(152,176,223,297,404,428,439,677)
OUT=ROOT/'records/reports/getup-demonstration-coverage'

def gravity_body(q):
    a,b,c,d=q[...,3],q[...,4],q[...,5],q[...,6]
    return np.stack([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],axis=-1)

def main():
    p=json.loads((ROOT/'project.json').read_bytes())
    node=p['goal_execution']['getup_self_contact_physical']
    src=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(src.read_bytes());folder=src.parent
    cfg=json.loads(checked(ROOT/node['protocol'],col['protocol_sha256']).read_bytes())
    crit=cfg['environment']['criteria']
    role='selected-first';br=col['branches'][role];sub=folder/role
    with np.load(checked(folder/'release-poses.npz',col['release_sha256'])) as z:poses=z['poses']
    with np.load(checked(sub/'pre-roll-standing.npz',br['standing_sha256'])) as z:targets=z['actual_target']
    fields=('qpos','qvel','original_feet','head_contact','active')
    buffers={key:[] for key in fields}
    for part in br['chunks']:
        if part['first']>400:break
        with np.load(checked(sub/part['file'],part['sha256'])) as z:
            assert np.array_equal(z['control'],np.arange(part['first'],part['last']+1))
            for key in fields:buffers[key].append(z[key])
    buf={key:np.concatenate(value) for key,value in buffers.items()}
    # Array row 0 is physical state 101. The corresponding previous sent command is target 100.
    q=buf['qpos'];v=buf['qvel'];assert q.shape[:2]==(300,896)
    joint=q[...,7:];gravity=gravity_body(q)
    tilt=np.degrees(np.arccos(np.clip(gravity[...,2],-1,1)))
    contact=np.concatenate([buf['head_contact'][...,None],buf['original_feet']],axis=2)
    height=q[...,2];previous=targets[:len(q)]
    result=json.loads(checked(ROOT/node['result'],node['result_sha256']).read_bytes())
    world_file=ROOT/'records/reports/getup-self-contact-physical/world-results.csv'
    with world_file.open() as f:worlds=[r for r in csv.DictReader(f) if r['role']==role]
    complete=np.array([int(r['complete']) for r in sorted(worlds,key=lambda r:int(r['world']))],dtype=bool)
    assert complete.sum()==result['roles'][role]['complete']
    valid=(tilt<=crit['tilt_max_deg'])&(abs(height-crit['nominal_height_m'])<=crit['height_tolerance_m'])
    valid&=buf['original_feet'].all(axis=2)&~buf['head_contact']&buf['active']
    held=np.lib.stride_tricks.sliding_window_view(valid,30,axis=0).all(axis=-1)
    # Look forward 1.6 seconds for a verified continuous 0.6-second two-foot interval.
    future=np.lib.stride_tricks.sliding_window_view(held,81,axis=0)
    good=future.any(axis=-1)
    good[:,list(FIXED)]=False
    good &= complete[None,:]&buf['active'][:len(good)]
    K,W=np.nonzero(good);t0=175-101
    rows=[]
    for w in FIXED:
        mask=(poses[W]==poses[w])&np.all(contact[K,W]==contact[t0,w],axis=1)
        k,world=K[mask],W[mask]
        if not len(k):
            rows.append(dict(query=w,query_complete=int(complete[w]),query_tilt_deg=tilt[t0,w],donors=0))
            continue
        # Equal weights across pose, actuator error and velocity observables; no future target motion or identity contributes to distance.
        angle=np.arccos(np.clip(gravity[k,world]@gravity[t0,w],-1,1))
        height_error=np.abs(height[k,world]-height[t0,w])
        qerr=np.sqrt(np.mean((joint[k,world]-joint[t0,w])**2,axis=1))
        preload=(previous[k,world]-joint[k,world])-(previous[t0,w]-joint[t0,w])
        drive=np.sqrt(np.mean(preload**2,axis=1))
        speed=np.sqrt(np.mean((v[k,world,6:]-v[t0,w,6:])**2,axis=1))
        base_speed=np.linalg.norm(v[k,world,:3]-v[t0,w,:3],axis=1)
        body_speed=np.linalg.norm(v[k,world,3:6]-v[t0,w,3:6],axis=1)
        quiet=(speed<=.25)&(body_speed<=.35)&(base_speed<=.04)
        distance=(angle/np.deg2rad(10))**2+(height_error/.012)**2+(qerr/.15)**2+(drive/.25)**2+(speed/1.5)**2+(base_speed/.12)**2+(body_speed/1.2)**2
        for cohort,indices in [('all',np.arange(len(k))),('similar-velocity',np.flatnonzero(quiet))]:
            if not len(indices):
                rows.append(dict(query=w,cohort=cohort,query_complete=int(complete[w]),query_tilt_deg=tilt[t0,w],donors=0))
                continue
            added=set()
            for ii in indices[np.argsort(distance[indices])] :
                donor=int(world[ii]);idx=int(k[ii])
                if donor in added:continue
                added.add(donor)
                wait=int(np.argmax(future[idx,donor]))
                rows.append(dict(query=w,query_complete=int(complete[w]),query_tilt_deg=tilt[t0,w],cohort=cohort,donors=len(np.unique(world[indices])),
                    rank=len(added),donor=donor,state=101+idx,full_state_distance=float(np.sqrt(distance[ii])),
                    gravity_error_deg=np.rad2deg(angle[ii]),height_error_mm=height_error[ii]*1000,joint_rms_rad=qerr[ii],
                    preload_rms_rad=drive[ii],speed_rms_rad_s=speed[ii],base_speed_error_m_s=base_speed[ii],body_speed_error_rad_s=body_speed[ii],start_of_stable_interval=101+idx+wait))
                if len(added)==3:break
    OUT.mkdir(exist_ok=True)
    all_keys=list(dict.fromkeys(key for r in rows for key in r))
    with (OUT/'nearest-successes.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=all_keys);wr.writeheader();wr.writerows(rows)
    scan=[]
    for w in FIXED:
        same_pose=poses[W]==poses[w]
        for control in range(101,176):
            j=control-101
            m=same_pose&np.all(contact[K,W]==contact[j,w],axis=1)
            t,u=K[m],W[m]
            # Filter inexpensive quantities first to avoid building every 14-joint comparison.
            def retain(mask):
                nonlocal t,u
                t,u=t[mask],u[mask]
            retain(np.abs(height[t,u]-height[j,w])<=.01)
            retain((gravity[t,u]@gravity[j,w])>=np.cos(np.deg2rad(5)))
            retain(np.linalg.norm(v[t,u,:3]-v[j,w,:3],axis=1)<=.04)
            retain(np.linalg.norm(v[t,u,3:6]-v[j,w,3:6],axis=1)<=.35)
            retain(np.sqrt(np.mean((v[t,u,6:]-v[j,w,6:])**2,axis=1))<=.25)
            retain(np.sqrt(np.mean((joint[t,u]-joint[j,w])**2,axis=1))<=.12)
            retain(np.sqrt(np.mean(((previous[t,u]-joint[t,u])-(previous[j,w]-joint[j,w]))**2,axis=1))<=.20)
            if len(t):
                best=np.argmin(np.sum((joint[t,u]-joint[j,w])**2,axis=1))
                peer=int(u[best]);frame=int(t[best])
                entry=(peer,frame+101,frame+101+int(np.argmax(future[frame,peer])))
            else:entry=('','','')
            scan.append(dict(query=w,control=control,complete=int(complete[w]),head=int(contact[j,w,0]),
                left=int(contact[j,w,1]),right=int(contact[j,w,2]),tilt_deg=tilt[j,w],nearby_successes=len(np.unique(u)),
                representative=entry[0],representative_state=entry[1],representative_stable=entry[2]))
    write_rows(OUT/'coverage-before-step175.csv',scan)
    print([(r['query'],r.get('donor'),round(r.get('gravity_error_deg',0),1),round(r.get('joint_rms_rad',0),2)) for r in rows if r.get('rank',1)==1])

if __name__=='__main__':main()
