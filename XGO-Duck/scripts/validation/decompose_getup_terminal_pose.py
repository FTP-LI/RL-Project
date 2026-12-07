"""Factor the trunk pose into the foot's world pose and the trunk pose relative to that foot."""
import argparse
from math import comb
import numpy as np
import mujoco
from review_getup_self_contact_physical import run_protocol,route
from measure_self_contact_physical import geometry
from review_roll_landing_net_progress import read_window
from check_getup_neck_target_handoff import write_rows


def main(key):
    n=route.read(route.PROJECT)['goal_execution'][key]
    f=route.ROOT/n['collection'];col=route.read(f,n['collection_sha256']);cfg=run_protocol(f.parent,n,col)
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    d=mujoco.MjData(model);geoms=[model.geom('robot/'+s+'_foot_collision').id for s in ('left','right')]
    trunk=model.body('robot/trunk_base').id
    def frame(q,j):
        d.qpos[:]=q;mujoco.mj_kinematics(model,d)
        rot=d.geom_xmat[geoms[j]].reshape(3,3).copy()
        origin=d.geom_xpos[geoms[j]].copy()
        return (rot,origin),(rot.T@d.xmat[trunk].reshape(3,3),rot.T@(d.xpos[trunk]-origin))
    def metrics(ground,relative):
        rot,origin=ground;rel,offset=relative
        up=(rot@rel)[:,2]
        return np.array([np.degrees(np.arctan2(np.linalg.norm(up[:2]),up[2])),1000*(origin+rot@offset)[2]])
    out=route.ROOT/'records/reports'/key.replace('_','-')
    decision=route.read(out/'decision.json');rows=[];joint_rows=[]
    for role in decision['role_order'][1:]:
        worlds=sorted(set(decision['exposures_by_role'][role])&{176,223,404,428,677})
        if not worlds:continue
        br=col['branches'][role];run=dict(role=role,prefix=col['prefix'],branch=br)
        tr=read_window(f.parent,run,worlds,176,550,('qpos','original_feet','head_contact'))
        target_file=f.parent/role/'pre-roll-standing.npz'
        assert route.sha(target_file)==br['standing_sha256']
        with np.load(target_file) as z:targets=z['actual_target'][:,worlds]
        if col.get('late_control') and role in decision['role_order'][2:]:
            anchor=decision['role_order'][1];limit=col['late_control']
            common=read_window(f.parent,dict(role=anchor,prefix=col['prefix'],branch=col['branches'][anchor]),worlds,176,limit,tuple(tr))
            for name,arr in common.items():tr[name][:limit-175]=arr
        for i,w in enumerate(worlds):
            with np.load(f.parent/role/'pivot-journal'/f'supported-rise-{w}.npz') as z:path=z['planned_qpos']
            for state in sorted({240,260,278,175+len(path),400,500,550}):
                if not 176<=state<=550:continue
                q=tr['qpos'][state-176,i];goal=path[min(state-176,len(path)-1)]
                for j,side in enumerate(('left','right')):
                    ag,ar=frame(q,j);pg,pr=frame(goal,j)
                    a,p=metrics(ag,ar),metrics(pg,pr)
                    g,r=metrics(ag,pr),metrics(pg,ar)
                    # Average both possible substitution orders. These are geometry identities, not causal shares of force.
                    external=.5*((g-p)+(a-r));internal=.5*((r-p)+(a-g))
                    np.testing.assert_allclose(a-p,external+internal,atol=1e-8)
                    row=dict(role=role,world=w,state=state,foot=side,touching=int(tr['original_feet'][state-176,i,j]),head=int(tr['head_contact'][state-176,i]))
                    for idx,unit in enumerate(('tilt_deg','height_mm')):
                        for label,value in [('actual',a),('planned',p),('foot_pose',external),('leg_shape',internal)]:row[label+'_'+unit]=value[idx]
                    rows.append(row)
                    if state!=550:continue
                    names=cfg['walking']['joint_names'];slots=[n for n,name in enumerate(names) if name.startswith(side+'_')]
                    assert len(slots)==5
                    addresses=np.array(col['qpos_joint_addresses'])[slots]
                    values={}
                    for mask in range(1<<len(slots)):
                        take=[g for g in range(len(slots)) if mask&(1<<g)]
                        hybrid=goal.copy();hybrid[addresses[take]]=q[addresses[take]]
                        _,shape=frame(hybrid,j)
                        values[mask]=(metrics(ag,shape)+metrics(pg,shape))*.5
                    parts=[]
                    for g,slot in enumerate(slots):
                        share=np.zeros(2)
                        for mask,val in values.items():
                            if mask&(1<<g):continue
                            share+=(values[mask|(1<<g)]-val)/(len(slots)*comb(len(slots)-1,mask.bit_count()))
                        parts.append(share)
                        joint_rows.append(dict(role=role,world=w,state=state,foot=side,joint=names[slot],
                            planned_rad=goal[addresses[g]],sent_rad=targets[state-1-100,i,slot],actual_rad=q[addresses[g]],
                            contribution_deg=share[0],contribution_mm=share[1]))
                    np.testing.assert_allclose(np.sum(parts,axis=0),internal,atol=.0001)
    write_rows(out/'terminal-foot-and-leg.csv',rows)
    write_rows(out/'terminal-leg-joints.csv',joint_rows)
    for row in rows:
        if row['state']==550 and row['world'] in (223,428):
            print(row['role'],row['world'],row['foot'],*[round(row[k],2) for k in ('actual_tilt_deg','planned_tilt_deg','foot_pose_tilt_deg','leg_shape_tilt_deg','foot_pose_height_mm','leg_shape_height_mm')])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');main(p.parse_args().stage)
