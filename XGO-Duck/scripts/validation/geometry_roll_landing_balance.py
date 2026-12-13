"""Use mesh vertices and point Jacobians to separate the two foot approaches. No integration."""
from analyze_walk_speed_tracking import ROOT,ROLES,table,read,digest
import numpy as np,mujoco as mj,csv
OUT=ROOT/'records/reports/roll-landing-balance'
def main():
    rows=[];stats=[]
    data=list(csv.DictReader((OUT/'worlds.csv').open()))
    spec=read(ROOT/'project.json')['goal_execution']['walk_stance_route']
    folder=ROOT/spec['collection'];assert digest(folder)==spec['collection_sha256']
    for role in ROLES:
        src=folder.parent/role
        f=src/'pivot-journal/native-planner.mjb'
        assert digest(f)==read(OUT.parent/'roll-forward-shortfall/head-models.json')[role]
        v=mj.MjModel.from_binary_path(str(f));d=mj.MjData(v);J=np.zeros((3,v.nv))
        geo=[]
        for side in ('left','right'):
            idx=v.geom('robot/'+side+'_foot_collision').id
            mesh=v.geom_dataid[idx];a=v.mesh_vertadr[mesh]
            assert v.geom_type[idx]==mj.mjtGeom.mjGEOM_MESH
            geo.append((idx,v.mesh_vert[a:a+v.mesh_vertnum[mesh]].astype(float)))
        chunk,=[c for c in read(folder)['branches'][role]['chunks'] if c['first']==601]
        f=src/chunk['file'];assert digest(f)==chunk['sha256']
        with np.load(f) as z:pose,vel,feet,ground=[z[n] for n in ('qpos','qvel','foot_contact','ground_contact')]
        worlds=[int(r['world']) for r in data if r['role']==role and r['branch']=='full']
        for k in range(639,647):
            group=[]
            for w in worlds:
                idx=k-601
                d.qpos[:]=pose[idx,w];d.qvel[:]=vel[idx,w]
                mj.mj_fwdPosition(v,d)
                r=dict(role=role,k=k,world=w,off643=int(not ground[42,w]),ground=int(ground[idx,w]),root=d.qvel[2]*1000)
                for i,(gid,cloud) in enumerate(geo):
                    rot=d.geom_xmat[gid].reshape(3,3);vertex=int(np.argmin(cloud@rot[2]))
                    point=rot@cloud[vertex]+d.geom_xpos[gid]
                    mj.mj_jac(v,d,J,None,point,v.geom_bodyid[gid])
                    dz=1000*J[2]*d.qvel
                    h='LR'[i]
                    r[h+'_contact']=int(feet[idx,w,i]);r[h+'_height']=point[2]*1000
                    r[h+'_speed']=dz.sum();r[h+'_trunk']=dz[3:6].sum()
                    for label,n in zip(('yaw','roll','hip','knee','ankle'),range(6+9*i,11+9*i)):
                        r[h+'_'+label]=dz[n];r[h+'_'+label+'_lever']=J[2,n]*1000
                    assert abs(dz.sum()-r['root']-r[h+'_trunk']-sum(r[h+'_'+l] for l in ('yaw','roll','hip','knee','ankle')))<1e-6
                group.append(r)
                if w in [82,94,461,725,768,713,236,628]:rows.append(r)
            for flag in (0,1):
                chosen=[r for r in group if r['off643']==flag]
                stats.append(dict(role=role,k=k,off643=flag,n=len(chosen),both=sum(r['L_contact']*r['R_contact'] for r in chosen),
                    **{key:np.median([r[key] for r in chosen]) for key in group[0] if key not in ('role','world','k','off643','ground','L_contact','R_contact')}))
    table(OUT/'foot-motion.csv',rows);table(OUT/'foot-medians.csv',stats)
    print('PASS',len(rows),len(stats))
if __name__=='__main__':main()
