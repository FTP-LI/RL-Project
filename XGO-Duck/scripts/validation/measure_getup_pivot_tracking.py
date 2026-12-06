"""Align the fitted free-base motion with the body that actually responds to joint commands."""
import json
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from mjlab.scene import Scene
from check_getup_planted_shift import ROOT,configured,checked,save

OUT=ROOT/'records/reports/getup-planted-pivot'


def main():
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_planted_pivot']
    p=checked(ROOT/n['collection'],n['collection_sha256']);raw=json.loads(p.read_bytes());folder=p.parent
    cfg=json.loads((folder/'protocol.json').read_bytes());dose=json.loads(checked(folder/'pivot-control.json',raw['pivot_dose_sha256']).read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();d=mujoco.MjData(model);root=model.body('robot/trunk_base').id
    geoms=[model.geom('robot/'+name+'_collision').id for name in ('left_foot','right_foot','head')]
    meshes=[]
    for g in geoms:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];meshes.append(model.mesh_vert[a:a+model.mesh_vertnum[m]].copy())
    def measure(q):
        d.qpos[:]=q;mujoco.mj_forward(model,d)
        v=[m@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g] for g,m in zip(geoms,meshes)]
        h=ConvexHull(np.concatenate([m[m[:,2]<=m[:,2].min()+.001,:2] for m in v[:2]])).equations
        return dict(height_mm=q[2]*1000,tilt_deg=np.degrees(np.arccos(np.clip(d.xmat[root].reshape(3,3)[2,2],-1,1))),
            head_mm=v[-1][:,2].min()*1000,margin_mm=-1000*np.max(h[:,:2]@d.subtree_com[root,:2]+h[:,2]))
    active=[r for r in dose['selection'] if r['eligible']];ids=[r['scene'] for r in active]
    if not ids:return
    b=raw['branches']['release-command'];sub=folder/'release-command';qs=[];feet=[];head=[]
    for ch in b['chunks']:
        with np.load(checked(sub/ch['file'],ch['sha256'])) as z:
            qs.extend(z['qpos'][:,ids]);feet.extend(z['original_feet'][:,ids].all(-1));head.extend(z['head_contact'][:,ids])
    q=np.array(qs);rows=[];movies=[];labels=[]
    for j,r in enumerate(active):
        w=r['scene'];duration=r['duration_controls']
        with np.load(folder/f'pivot-path-{w}.npz') as z:path=z['physical_qpos']
        frames=[];actual=[];times=[];tilts=[]
        for t in range(duration+1):
            i=cfg['left_hip']['pivot']['control']-cfg['sequence']['boundary_controls'][0]-1+t
            point=(len(path)-1)*t/duration;k=min(int(point),len(path)-2)
            vel=np.zeros(model.nv);mujoco.mj_differentiatePos(model,vel,1.,path[k],path[k+1])
            expected=path[k].copy();mujoco.mj_integratePos(model,expected,vel,point-k)
            a=measure(q[i,j]);e=measure(expected)
            frames.append(expected);actual.append(q[i,j]);times.append((i+1)*20);tilts.append((e['tilt_deg'],a['tilt_deg']))
            row=dict(scene=w,release_ms=(i+1)*20,progress=t/duration,
                head_contact=int(head[i][j]),both_feet=int(feet[i][j]))
            for metric in a:row['measured_'+metric]=a[metric];row['planned_'+metric]=e[metric]
            rows.append(row)
        movies.extend((frames,actual));labels.extend([(times,column) for column in zip(*tilts)])
    if len(ids)==2 and all(len(m)==len(movies[0]) for m in movies):
        from render_getup_recovery_stages import render_movie
        render_movie(folder,OUT/'planned-measured.mp4',np.repeat(ids,2),movies,labels,['planned','measured']*2,range(len(movies[0])))
    save(OUT,'planned-measured.csv',rows)
    print([r for r in rows if r['progress']==1])


if __name__=='__main__':main()
