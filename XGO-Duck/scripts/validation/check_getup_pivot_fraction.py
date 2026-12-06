"""Screen how much the feet must rotate, keeping the support and head-clearance criteria fixed."""
import json
import numpy as np
import mujoco
from mjlab.scene import Scene
from check_getup_planted_shift import solve_posture,ROOT,configured,save,checked


def main():
    source=ROOT/'records/reports/getup-planted-shift'
    out=ROOT/'records/reports/getup-planted-pivot'
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_paired_route']
    p=checked(ROOT/node['collection'],node['collection_sha256']);raw=json.loads(p.read_bytes())
    cfg=json.loads((p.parent/'protocol.json').read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    normals=np.array(json.loads((source/'sole-reference.json').read_bytes())['normal_local'])
    br=raw['branches']['release-command'];ch=br['chunks'][0];folder=p.parent/'release-command'
    with np.load(checked(folder/ch['file'],ch['sha256'])) as z:
        assert z['control'][74]==175
        poses=z['qpos'][74].astype(float);q=z['quaternion'][74]
        gate=(1-2*(q[:,1]**2+q[:,2]**2)<=np.cos(np.deg2rad(25)))&z['original_feet'][74].all(1)&z['head_contact'][74]
    rows=[]
    for fraction in (.25,.5,.75,1.):
        for w in np.flatnonzero(gate):
            row,*_=solve_posture(model,data,poses[w],raw['qpos_joint_addresses'],normals,pivot=True,full_range=True,generate_path=False,turn_fraction=fraction)
            rows.append(dict(scene=w,fraction=fraction,**row))
        print(fraction,[int(r['scene']) for r in rows if r['fraction']==fraction and r['geometry_pass']],flush=True)
    save(out,'fraction-screen.csv',rows)


if __name__=='__main__':main()
