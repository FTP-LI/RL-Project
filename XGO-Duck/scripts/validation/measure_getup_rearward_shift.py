"""Read actual COM movement in the original facing direction beside the two planned paths."""
import json
import numpy as np
import mujoco
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,write_rows


def main():
    key='getup_rearward_reserve';node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    file=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(file.read_bytes())
    cfg=json.loads(checked(ROOT/node['protocol'],node['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    root=model.body('robot/trunk_base').id
    feet=[model.geom('robot/'+side+'_foot_collision').id for side in ('left','right')]
    rows=[];roles=cfg['standing_pair']['roles'][1:];worlds=sorted(map(int,cfg['rearward_paths']))
    records=json.loads(checked(file.parent/'settled-leg-adjustment.json',col['adjustment_sha256']).read_bytes())
    logs={(r['role'],r['world'],r['control']):r for r in records}
    neck=col['qpos_joint_addresses'][cfg['walking']['joint_names'].index('neck_pitch')]
    ref={};start={};facing={}
    def position(q):
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        return data.subtree_com[root,:2].copy()
    for role in roles:
        b=col['branches'][role];folder=file.parent/role;states={}
        for part in b['chunks']:
            lo=max(375,part['first']);hi=min(550,part['last'])
            if hi<lo:continue
            with np.load(checked(folder/part['file'],part['sha256'])) as z:
                s=slice(lo-part['first'],hi-part['first']+1);qq=z['qpos'][s,worlds];hh=z['head_contact'][s,worlds]
                states.update(zip(range(lo,hi+1),zip(qq,hh)))
        if role==roles[0]:common=states[375]
        states[375]=common
        for i,w in enumerate(worlds):
            with np.load(folder/'pivot-journal'/f'supported-rise-{w}.npz') as z:path=z['planned_qpos']
            if role==roles[0]:
                start[w]=position(common[0][i]);unit=data.xmat[root].reshape(3,3)[:2,0].copy();facing[w]=unit/np.linalg.norm(unit)
            for k in range(375,550):
                q,h=states[k];q=q[i];p=path[min(k-175,len(path)-1)];unit=facing[w]
                measured=1000*(position(q)-start[w])@unit
                # Use the same collision-frame origins as the planner. This measures foot motion,
                # including rotation about a contact, rather than assuming every movement is slip.
                foot_x=1000*data.geom_xpos[feet,:2]@unit
                planned=1000*position(p)@unit
                if role==roles[0]:ref[w,k]=(measured,planned,p[neck],foot_x.copy())
                m0,p0,neck0,feet0=ref[w,k];np.testing.assert_allclose(p[neck],neck0,atol=1e-8,rtol=0)
                load=logs[role,w,k]['foot_load_bw']
                rows.append(dict(role=role,world=w,control=k,elapsed_ms=(k-375)*20,actual_forward_mm=measured,
                    actual_rearward_vs_first_mm=m0-measured,planned_rearward_vs_first_mm=p0-planned,
                    left_foot_rearward_vs_first_mm=feet0[0]-foot_x[0],right_foot_rearward_vs_first_mm=feet0[1]-foot_x[1],
                    com_relative_to_foot_midpoint_rearward_mm=(m0-measured)-(feet0-foot_x).mean(),
                    actual_neck_rad=q[neck],nominal_neck_rad=p[neck],head=int(h[i]),left_load_bw=load[0],right_load_bw=load[1]))
    write_rows(ROOT/'records/reports/getup-rearward-reserve'/'rearward-traces.csv',rows)
if __name__=='__main__':main()
