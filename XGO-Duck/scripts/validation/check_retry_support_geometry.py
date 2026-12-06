"""Compare projected center of mass against a near-sole support outline at the retry clock."""
import argparse
import json
import numpy as np
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from preflight_nominal_low_friction_upright_target import ContactGeometry
from check_getup_35_transfer import checked
from check_getup_rebound import FIXED,ROOT,read_trace,measure
from verify_getup_rebound import save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',action='store_true')
    trial=parser.parse_args().trial
    key='getup_official_retry' if trial else 'getup_rebound'
    out=ROOT/'records/reports/getup-official-retry'
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    path=checked(ROOT/n['collection'],n['collection_sha256']);folder=path.parent
    cfg=json.loads((folder/'protocol.json').read_bytes());raw=json.loads(path.read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile()
    limits=dict(zip(cfg['walking']['joint_names'],cfg['environment']['joint_limits']))
    geom=ContactGeometry(model,{'support_mesh_vertex_band_m':.002},limits)
    rows=[]
    for role,br in raw['branches'].items():
        if not trial and role not in ('original-first','original-repeat'):continue
        sub=folder/role;t,entered=read_trace(sub,br)
        with np.load(sub/'release-poses.npz') as z:poses=z['poses']
        chunks=[]
        for part in br['chunks'][:3]:
            with np.load(sub/part['file']) as z:chunks.append(z['qpos'])
        positions=np.concatenate(chunks)
        for r in measure(t,entered):
            w=r['scene']
            if w not in FIXED or poses[w]!='supine' or (r['regain_ms'] is not None and r['regain_ms']<=600):continue
            start=(r['onset_ms']+600)//20-1
            for delay in (0,5,15,30,50):
                k=start+delay;g=geom.geometry(positions[k,w]);hull=geom.support(g['foot_vertices'])
                margin=geom.margin(g['com'],hull)
                assert margin is not None
                # Outward normal of the closest half-space, expressed in robot forward/left axes.
                edge=hull[np.argmax(hull[:,:2]@g['com'][:2]+hull[:,2]),:2]
                frame=geom.data.xmat[model.body('robot/trunk_base').id].reshape(3,3)
                forward=frame[:2,0]/np.linalg.norm(frame[:2,0]);left=np.array([-forward[1],forward[0]])
                rows.append(dict(role=role,scene=w,elapsed_ms=delay*20,tilt_deg=t[k,w],head_gap_mm=1000*g['head_gap'],
                    foot_margin_mm=1000*margin,outward_forward=edge@forward,outward_left=edge@left))
    save(out,'geometry-trial.csv' if trial else 'geometry-reference.csv',rows)


if __name__=='__main__':main()
