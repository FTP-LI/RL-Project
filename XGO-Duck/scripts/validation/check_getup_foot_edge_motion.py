"""Separate displacement of the body center and the front edge of the soles in matched get-ups."""
import csv
import json
import numpy as np
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from preflight_nominal_low_friction_upright_target import ContactGeometry
from check_getup_35_transfer import checked, ROOT
from verify_getup_rebound import save


def main():
    out=ROOT/'records/reports/getup-official-retry'
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_rebound']
    path=checked(ROOT/n['collection'],n['collection_sha256']);folder=path.parent
    cfg=json.loads((folder/'protocol.json').read_bytes());raw=json.loads(path.read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile()
    geom=ContactGeometry(model,{'support_mesh_vertex_band_m':.002},dict(zip(cfg['walking']['joint_names'],cfg['environment']['joint_limits'])))
    with (ROOT/'records/reports/getup-35-transfer/matches.csv').open() as f:matches=list(csv.DictReader(f))
    rows=[]
    for role in ('original-first','original-repeat'):
        part=raw['branches'][role]['chunks'][0];sub=folder/role
        with np.load(checked(sub/part['file'],part['sha256'])) as f:
            q=f['qpos'];feet=f['foot_contact'];head=f['head_contact']
        for match in (r for r in matches if r['role']==role):
            for label,world,at in [('focus',match['scene'],match['scene_ms']),('reference',match['reference'],match['reference_ms'])]:
                w=int(world);k=int(at)//20-1
                for ms in range(0,301,20):
                    i=k+ms//20;g=geom.geometry(q[i,w])
                    if ms==0:
                        forward=geom.data.xmat[model.body('robot/trunk_base').id].reshape(3,3)[:2,0].copy()
                        forward/=np.linalg.norm(forward)
                    vertices=np.concatenate([v[v[:,2]<=v[:,2].min()+.002,:2] for v in g['foot_vertices']])
                    edge=np.max(vertices@forward);center=g['com'][:2]@forward
                    centers=g['foot_positions'][:,:2]@forward
                    if ms==0:edge0,center0,centers0=edge,center,centers.copy()
                    rows.append(dict(role=role,scene=match['scene'],reference=match['reference'],branch=label,world=w,
                        elapsed_ms=ms,front_clearance_mm=(edge-center)*1000,edge_shift_mm=(edge-edge0)*1000,
                        com_shift_mm=(center-center0)*1000,left_center_shift_mm=(centers[0]-centers0[0])*1000,
                        right_center_shift_mm=(centers[1]-centers0[1])*1000,left=int(feet[i,w,0]),right=int(feet[i,w,1]),head=int(head[i,w])))
    paths={}
    for row in rows:
        paths.setdefault(tuple(row[key] for key in ('role','scene','reference','branch')),[]).append(row)
    travel=[]
    for (role,scene,ref,label),segment in paths.items():
        values={'air':0.,'ground':0.,'transition':0.}
        for a,b in zip(segment,segment[1:]):
            key='transition' if a['right']!=b['right'] else 'ground' if a['right'] else 'air'
            values[key]+=b['right_center_shift_mm']-a['right_center_shift_mm']
        assert np.isclose(sum(values.values()),segment[-1]['right_center_shift_mm'])
        travel.append(dict(role=role,scene=scene,reference=ref,branch=label,world=segment[0]['world'],
            air_mm=values['air'],ground_mm=values['ground'],transition_mm=values['transition'],
            end_both=int(segment[-1]['left'] and segment[-1]['right'])))
    save(out,'right-foot-travel.csv',travel)
    save(out,'matched-foot-edge.csv',rows)


if __name__=='__main__':main()
