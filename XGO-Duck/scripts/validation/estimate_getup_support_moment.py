"""Estimate the net ground wrench from recorded whole-body linear and angular momentum."""
import argparse
import json
import numpy as np
import mujoco
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,write_rows


def main(key):
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/n['protocol'],n['protocol_sha256']).read_bytes());roles=cfg['standing_pair']['roles'][1:]
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();d=mujoco.MjData(model)
    root=model.body('robot/trunk_base').id;mass=model.body_subtreemass[root];dt=cfg['environment']['criteria']['step_dt']
    gravity=np.asarray(model.opt.gravity);worlds=[176,223,404,428,677]
    adjust=json.loads(checked(f.parent/'settled-leg-adjustment.json',col['adjustment_sha256']).read_bytes())
    loads={(r['role'],r['world'],r['control']):sum(r['foot_load_bw']) for r in adjust}
    rows=[]
    for role in roles:
        states={}
        for owner,first,last in [(roles[0],399,400),(role,401,550)]:
            for part in col['branches'][owner]['chunks']:
                lo=max(first,part['first']);hi=min(last,part['last'])
                if hi<lo:continue
                with np.load(checked(f.parent/owner/part['file'],part['sha256'])) as z:
                    sl=slice(lo-part['first'],hi-part['first']+1)
                    qa=z['qpos'][sl,worlds];va=z['qvel'][sl,worlds];ha=z['head_contact'][sl,worlds]
                for i,k in enumerate(range(lo,hi+1)):states[k]=(qa[i],va[i],ha[i])
        for i,w in enumerate(worlds):
            cm=[];vel=[];momentum=[];direction=[];heads=[]
            for k in range(399,551):
                q,v,head=states[k];d.qpos[:]=q[i];d.qvel[:]=v[i]
                mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                cm.append(d.subtree_com[root].copy());vel.append(d.subtree_linvel[root].copy())
                momentum.append(d.subtree_angmom[root].copy());heads.append(int(head[i]))
                axis=d.xmat[root].reshape(3,3)[:2,0].copy();direction.append(axis/np.linalg.norm(axis))
            cm=np.asarray(cm);vel=np.asarray(vel);momentum=np.asarray(momentum)
            acc=(vel[2:]-vel[:-2])/(2*dt);hdot=(momentum[2:]-momentum[:-2])/(2*dt)
            forces=mass*(acc-gravity);mom0=hdot+np.cross(cm[1:-1],forces)
            for t,k in enumerate(range(400,550)):
                force=forces[t];up=force[2]/(-mass*gravity[2]);unit=direction[t+1]
                cop=None
                if up>.2:
                    xy=np.array([-mom0[t,1],mom0[t,0]])/force[2]
                    cop=1000*float((xy-cm[t+1,:2])@unit)
                rows.append(dict(role=role,world=w,control=k,forward_speed_m_s=vel[t+1,:2]@unit,
                    forward_acceleration_m_s2=acc[t,:2]@unit,cop_ahead_of_com_mm=cop,
                    inferred_vertical_force_bw=up,solved_both_feet_bw=loads[role,w,k],
                    head_contact_in_centered_window=max(heads[t:t+3])))
    out=ROOT/'records/reports'/key.replace('_','-');write_rows(out/'estimated-support-moment.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');main(p.parse_args().stage)
