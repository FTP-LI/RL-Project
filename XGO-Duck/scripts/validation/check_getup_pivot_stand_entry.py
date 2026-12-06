"""Replay the first stand-policy request at the measured end of each pivot hold."""
import json
import numpy as np
import onnxruntime as ort
from check_getup_35_transfer import ROOT, checked
from verify_getup_rebound import save


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_planted_pivot']
    collection=checked(ROOT/node['collection'],node['collection_sha256'])
    raw=json.loads(collection.read_bytes()); folder=collection.parent
    cfg=json.loads((folder/'protocol.json').read_bytes())
    plan=cfg['left_hip']['pivot']; branch=raw['branches']['release-command']
    sub=folder/'release-command'; model=cfg['models']['stand-and-base']
    opt=ort.SessionOptions();opt.intra_op_num_threads=1
    actor=ort.InferenceSession(str(checked(ROOT/model['model'],model['model_sha256'])),opt,providers=['CPUExecutionProvider'])
    home=np.asarray(cfg['policy_home']['stand-and-base'])
    lo,hi=np.asarray(cfg['environment']['joint_limits']).T
    journal=json.loads(checked(folder/'pivot-control.json',raw['pivot_dose_sha256']).read_bytes())
    out=[]
    with np.load(checked(sub/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
        observations=z['actor_input'];previous=z['actual_target']
    for item in journal['selection']:
        if not item['eligible']:continue
        w=item['scene'];k=plan['control']+item['duration_controls']+plan['hold_controls']
        part=next(p for p in branch['chunks'] if p['first']<=k<=p['last'])
        with np.load(checked(sub/part['file'],part['sha256'])) as z:
            j=k-part['first'];q=z['quaternion'][j,w]
            tilt=np.degrees(np.arccos(np.clip(1-2*(q[1]**2+q[2]**2),-1,1)))
            omega=np.linalg.norm(z['angular_velocity'][j,w])
            feet=z['original_feet'][j,w].all();head=z['head_contact'][j,w]
            height=z['height'][j,w]
        i=k-cfg['sequence']['boundary_controls'][0]
        x=observations[i,w].copy()
        x[6:20]+=np.asarray(cfg['environment']['model_home'])-home
        x[34:]=0  # First STAND request starts with empty policy history and zero walking command.
        action=actor.run(None,{actor.get_inputs()[0].name:x[None]})[0][0]
        assert np.isfinite(action).all()
        delta=np.clip(home+action,lo,hi)-previous[i-1,w]
        cap=cfg['sequence']['controller']['bridge_slew_rad_s']*cfg['environment']['criteria']['step_dt']
        out.append(dict(scene=w,before_control=k,release_ms=i*20,height_mm=height*1000,tilt_deg=tilt,
            angular_speed_rad_s=omega,both_feet=int(feet),head_contact=int(head),stand_raw_target_gap_rad=np.abs(delta).max(),
            first_slew_capped_gap_rad=np.abs(np.clip(delta,-cap,cap)).max(),
            posture_screen=int(feet and tilt<=15 and omega<=1)))
    save(ROOT/'records/reports/getup-planted-pivot','stand-entry.csv',out)
    print(out)


if __name__=='__main__':main()
