"""Find the nearest actual collision surface at uncredited forward rotations, then test local joint sensitivity."""
import csv
import json
import numpy as np
import mujoco
from mjlab.scene import Scene
from check_getup_planted_shift import ROOT,configured,checked,save
from review_roll_landing_net_progress import read_window
from roll_metrics import progress

OUT=ROOT/'records/reports/getup-guidance-full-route'


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_guidance_full_route']
    src=checked(ROOT/node['collection'],node['collection_sha256']);raw=json.loads(src.read_bytes())
    folder=src.parent;cfg=json.loads((folder/'protocol.json').read_bytes());start=cfg['composition']['roll_start_control']
    model=Scene(configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    names=['left_foot','right_foot','head'];geoms=[model.geom('robot/'+n+'_collision').id for n in names];verts=[]
    for geom in geoms:
        mesh=model.geom_dataid[geom];i=model.mesh_vertadr[mesh];verts.append(model.mesh_vert[i:i+model.mesh_vertnum[mesh]].copy())
    def heights(q):
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        return np.array([(points@data.geom_xmat[g].reshape(3,3)[2,:]+data.geom_xpos[g,2]).min()*1000 for points,g in zip(verts,geoms)])
    order=cfg['walking']['joint_names'];addr=raw['qpos_joint_addresses']
    limits=np.array(cfg['environment']['joint_limits']);rows=[]
    with (OUT/'roll-loss-pairs.csv').open() as f:pairs=list(csv.DictReader(f))
    for pair in pairs:
        role=pair['role'];world=int(pair['miss']);match=int(pair['matched'])
        run=dict(prefix=raw['prefix'],role=role,branch=raw['branches'][role])
        tr=read_window(folder,run,[world,match],start,start+75,('qpos','quaternion','ground_contact','head_contact','original_feet'))
        geom,support,_=progress(tr);geom=np.degrees(geom);support=np.degrees(support)
        for col,w in enumerate([world,match]):
            dg=np.diff(geom[:,col],prepend=0);ds=np.diff(support[:,col],prepend=0)
            lost=(dg-ds>1.)&~tr['ground_contact'][:,col]
            for t in np.flatnonzero(lost):
                q=tr['qpos'][t,col].astype(float);base=heights(q)
                near=int(np.argmin(base))
                row=dict(role=role,miss=world,reference=match,world=w,variant='miss' if col==0 else 'matched',
                    roll_ms=int(t*20),geometric_deg=float(geom[t,col]),omitted_deg=float(dg[t]-ds[t]),
                    previous_ground=int(tr['ground_contact'][t-1,col]),next_ground=int(tr['ground_contact'][t+1,col]) if t+1<len(geom) else '',
                    nearest=names[near],head_mm=base[2],left_mm=base[0],right_mm=base[1])
                for label,joints in [('ankles',['left_ankle','right_ankle']),('knees',['left_knee','right_knee']),
                        ('hip_pitch',['left_hip_pitch','right_hip_pitch']),('neck',['neck_pitch']),('head',['head_pitch'])]:
                    # Mirrored flexion uses opposite coordinates on the right leg in the official model.
                    indices=[order.index(n) for n in joints];a=np.asarray(addr)[indices]
                    for sign,suffix in [(1,'plus'),(-1,'minus')]:
                        test=q.copy();delta=np.array([-.02 if n.startswith('right_') else .02 for n in joints])*sign
                        test[a]=np.clip(q[a]+delta,limits[indices,0],limits[indices,1])
                        row[label+'_'+suffix+'_mm']=float(heights(test).min()-base.min())
                rows.append(row)
    save(OUT,'gap-geometry.csv',rows)
    print('Sampled missing-contact frames:',len(rows),flush=True)


if __name__=='__main__':main()
