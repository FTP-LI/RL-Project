"""Disentangle pre-existing center-of-mass velocity from right-foot advance around 35 degrees."""
import csv
import json
from collections import defaultdict
import mujoco
import numpy as np
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save


def main():
    out=ROOT/'records/reports/getup-swing-step'
    ledger=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_rebound']
    path=checked(ROOT/ledger['collection'],ledger['collection_sha256'])
    raw=json.loads(path.read_bytes());cfg=json.loads((path.parent/'protocol.json').read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    foot=model.geom('robot/right_foot_collision').id;root=model.body('robot/trunk_base').id
    with (ROOT/'records/reports/getup-35-transfer/matches.csv').open() as f:matches=list(csv.DictReader(f))
    rows=[]
    for role in ('original-first','original-repeat'):
        br=raw['branches'][role];part=br['chunks'][0]
        with np.load(checked(path.parent/role/part['file'],part['sha256'])) as z:q=z['qpos']
        def motion(w,k):
            data.qpos[:]=q[k,w];mujoco.mj_forward(model,data)
            axis=data.xmat[root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
            xyz=[]
            for i in range(k-21,k+16):
                data.qpos[:]=q[i,w];mujoco.mj_forward(model,data)
                xyz.append([data.subtree_com[root,:2]@axis,data.geom_xpos[foot,:2]@axis])
            xyz=np.array(xyz)
            return (xyz[1:]-xyz[:-1])/.02,1000*(xyz[1:]-xyz[21])
        for m in (r for r in matches if r['role']==role):
            a,pa=motion(int(m['scene']),int(m['scene_ms'])//20-1)
            b,pb=motion(int(m['reference']),int(m['reference_ms'])//20-1)
            for idx,(v,d) in enumerate(zip(b-a,pb-pa)):
                rows.append(dict(role=role,scene=m['scene'],reference=m['reference'],end_ms=(idx-20)*20,
                    com_speed_gap_m_s=v[0],foot_speed_gap_m_s=v[1],com_displacement_gap_mm=d[0],foot_displacement_gap_mm=d[1]))
    save(out,'approach-pairs.csv',rows)
    grouped=defaultdict(list)
    for r in rows:grouped[r['role'],r['scene'],r['end_ms']].append(r)
    summary=[]
    for (role,w,ms),group in grouped.items():
        summary.append(dict(role=role,scene=w,end_ms=ms,matches=len(group),
            **{k:np.median([r[k] for r in group]) for k in rows[0] if k.endswith(('_m_s','_mm'))}))
    save(out,'approach-groups.csv',summary)


if __name__=='__main__':main()
