"""Recompute the controller's 25-sample observation gate beside the physical standing gates."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from check_getup_rebound import FIXED


def main(key='getup_settled_target'):
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    colfile=checked(ROOT/n['collection'],n['collection_sha256'])
    col=json.loads(colfile.read_bytes())
    cfg=json.loads(checked(ROOT/n['protocol'],n['protocol_sha256']).read_bytes())
    gate=cfg['sequence']['controller'];out=ROOT/'records/reports'/key.replace('_','-')
    controls=range(550-gate['standing_dwell_controls']+1,551)
    roles=cfg['standing_pair']['roles'];rows=[];detail=[]
    for role in roles:
        path=colfile.parent/role
        with np.load(checked(path/'pre-roll-standing.npz',col['branches'][role]['standing_sha256'])) as f:
            obs=f['actor_input'][controls.start-100:451,list(FIXED),:6]
            modes=f['mode'][450,list(FIXED)]
        g=obs[:,:,3:6];norm=np.linalg.norm(g,axis=-1)
        tilt=np.degrees(np.arccos(np.clip(-g[:,:,2]/norm,-1,1)))
        speed=np.linalg.norm(obs[:,:,:3],axis=-1)
        angle_ok=(-g[:,:,2]>=norm*np.cos(np.radians(gate['observed_tilt_max_deg'])))&(norm>0)
        speed_ok=speed<=gate['observed_angular_speed_max_rad_s']
        for j,w in enumerate(FIXED):
            ok=angle_ok[:,j]&speed_ok[:,j]
            assert bool(ok.all())==(modes[j]==1),(role,w,ok,modes[j])
            missed=np.array(list(controls))[~ok]
            rows.append(dict(role=role,world=w,passed_observations=int(ok.sum()),required=len(controls),
                first_miss=int(missed[0]) if len(missed) else '',last_miss=int(missed[-1]) if len(missed) else '',
                tilt_misses=int((~angle_ok[:,j]).sum()),speed_misses=int((~speed_ok[:,j]).sum()),
                worst_observed_tilt_deg=float(tilt[:,j].max()),mode_at_550=int(modes[j])))
            for i,k in enumerate(controls):
                detail.append(dict(role=role,world=w,control=k,observed_tilt_deg=float(tilt[i,j]),observed_speed_rad_s=float(speed[i,j]),ready=int(ok[i])))
    write_rows(out/'observed-handoff.csv',rows);write_rows(out/'observed-handoff-traces.csv',detail)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',nargs='?',default='getup_settled_target');main(parser.parse_args().stage)
