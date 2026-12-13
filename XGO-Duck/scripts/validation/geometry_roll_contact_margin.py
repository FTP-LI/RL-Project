"""Read archived head mesh height and the instantaneous velocity of the lowest vertex. No integration."""
from pathlib import Path
import csv,hashlib
import mujoco as mj
import numpy as np
from analyze_walk_speed_tracking import ROOT,table,read,ROLES,digest,dump
base=ROOT/'records/reports/roll-forward-shortfall'
out=base.parent/'roll-contact-margin'
def main():
    node=read(ROOT/'project.json')['goal_execution']['walk_stance_route']
    path=ROOT/node['collection']
    assert digest(path)==node['collection_sha256']
    ledger=read(path)
    with (base/'worlds.csv').open() as f:worlds=list(csv.DictReader(f))
    records=[];stats=[];files={}
    for role in ROLES:
        folder=path.parent/role
        model=folder/'pivot-journal/native-planner.mjb'
        files[role]=digest(model)
        v=mj.MjModel.from_binary_path(str(model))
        assert files[role]==read(base/'head-models.json')[role]
        addr=[k-1 for k in ledger['qpos_joint_addresses'][5:9]]
        data=mj.MjData(v);idx=v.geom('robot/head_collision').id
        mid=v.geom_dataid[idx];a=v.mesh_vertadr[mid]
        cloud=v.mesh_vert[a:a+v.mesh_vertnum[mid]].astype(float)
        assert len(cloud)>0
        jac=np.empty((3,v.nv))
        chunk,=[c for c in ledger['branches'][role]['chunks'] if c['first']==601]
        src=folder/chunk['file'];assert digest(src)==chunk['sha256']
        with np.load(src) as z:tr={k:z[k] for k in ('qpos','qvel','head_contact','ground_contact','head_penetration_m')}
        current={int(r['world']):r for r in worlds if r['role']==role}
        for k in range(617,627):
            sample=[]
            for w,z in current.items():
                j=k-601
                data.qpos[:]=tr['qpos'][j,w];data.qvel[:]=tr['qvel'][j,w]
                mj.mj_fwdPosition(v,data)
                rot=data.geom_xmat[idx].reshape(3,3)
                vertex=int(np.argmin(cloud@rot[2]))
                point=rot@cloud[vertex]+data.geom_xpos[idx]
                mj.mj_jac(v,data,jac,None,point,v.geom_bodyid[idx])
                dz=jac[2]*data.qvel
                h=point[2]*1000
                row=dict(role=role,world=w,k=k,off625=z['air625'],vertex=vertex,
                    head=int(tr['head_contact'][j,w]),ground=int(tr['ground_contact'][j,w]),height_mm=h,
                    depth_mm=float(tr['head_penetration_m'][j,w])*1000,vz_mm_s=1000*dz.sum(),
                    root_vz=1000*dz[2],trunk_rotation=1000*dz[3:6].sum(),joints=1000*dz[6:].sum())
                for m,ix in zip(('neck','pitch','yaw','roll'),addr):
                    row[m+'_lever']=jac[2,ix]*1000
                    row[m+'_speed']=data.qvel[ix]
                    row[m+'_vertical']=dz[ix]*1000
                assert abs(row['joints']-sum(row[m+'_vertical'] for m in ('neck','pitch','yaw','roll')))<1e-6
                sample.append(row)
                if w in (82,94,461,725,768):records.append(row)
            for off in ['0','1']:
                group=[r for r in sample if r['off625']==off]
                stats.append(dict(role=role,k=k,off625=off,count=len(group),contact=sum(r['head'] for r in group),
                    max_depth_discrepancy_mm=max(abs(max(-r['height_mm'],0)-r['depth_mm']) for r in group),
                    **{key:float(np.median([r[key] for r in group])) for key in [k for k in group[0] if k not in ('role','world','k','off625','vertex','head','ground')]}))
    table(out/'head-points.csv',records);table(out/'head-groups.csv',stats);dump(out/'head-models.json',files)
    print('PASS',len(records),len(stats),max(t['max_depth_discrepancy_mm'] for t in stats))
if __name__=='__main__':main()
