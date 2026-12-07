"""Reconstruct every stationary target from the measured joints, load flags and the shared late entry."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows

def main():
    key='getup_settled_leg_tracking'
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/n['collection'],n['collection_sha256'])
    c=json.loads(f.read_bytes());cfg=json.loads(checked(ROOT/n['protocol'],n['protocol_sha256']).read_bytes())
    out=ROOT/'records/reports'/key.replace('_','-');score=json.loads((out/'decision.json').read_bytes())
    roles=score['role_order'];a,b,alt=roles[1:];k0=c['late_control']
    assert k0==335 and c['late_fork'][a]==c['late_fork'][b]==c['late_fork'][alt]
    rows=json.loads(checked(f.parent/'settled-leg-adjustment.json',c['adjustment_sha256']).read_bytes())
    names=cfg['walking']['joint_names'];leg=[i for i,n in enumerate(names) if n.startswith(('left_','right_'))]
    limits=np.array(cfg['environment']['joint_limits'])
    states={};sent={}
    for role in (a,alt):
        branch=c['branches'][role];d=f.parent/role
        with np.load(checked(d/'pre-roll-standing.npz',branch['standing_sha256'])) as z:sent[role]=z['actual_target']
        for part in branch['chunks']:
            lo=max(k0,part['first']);hi=min(549,part['last'])
            if lo>hi:continue
            with np.load(checked(d/part['file'],part['sha256'])) as z:
                q=z['qpos']
                for k in range(lo,hi+1):
                    if role==a and k==k0 or role==alt and k>k0:states[k]=q[k-part['first']]
    addressed=np.array(c['qpos_joint_addresses']);result=[]
    for w in sorted(set(r['world'] for r in rows)):
        paths=[]
        for role in (a,b,alt):
            with np.load(f.parent/role/'pivot-journal'/f'supported-rise-{w}.npz') as z:paths.append(z['planned_qpos'])
        for p in paths[1:]:np.testing.assert_array_equal(p,paths[0])
        nominal=paths[0][-1,addressed].astype(np.float32);offset=np.zeros_like(nominal)
        exposed=[];peak=0;enabled=0
        for r in (r for r in rows if r['world']==w):
            k=r['control'];q=states[k][w]
            support=min(r['foot_load_bw'])>=.01 and (1-2*(q[4]**2+q[5]**2))>=np.cos(np.deg2rad(25)) and q[2]>=.110
            assert bool(support)==r['supported']
            if support:
                enabled+=1;offset[leg]=np.clip(offset[leg]+.1*(nominal[leg]-q[addressed[leg]]),-.12,.12)
            np.testing.assert_allclose(offset,r['requested_offset_rad'],atol=2e-6,rtol=0)
            prev=sent[a if k==k0 else alt][k-101,w]
            def deliver(target):return prev+np.clip(np.clip(target,limits[:,0],limits[:,1])-prev,-.04,.04)
            actual=sent[alt][k-100,w]
            np.testing.assert_allclose(actual,deliver(nominal+offset),atol=3e-5,rtol=0)
            delta=float(np.max(np.abs(actual-deliver(nominal))))
            assert abs(delta-r['peak_delivered_rad'])<3e-5
            peak=max(peak,delta)
            if delta>3e-5:exposed.append(k)
        result.append(dict(world=w,controls_supported=enabled,first_delivered=exposed[0] if exposed else '',changed_controls=len(exposed),maximum_delivered_rad=peak))
    write_rows(out/'actual-correction.csv',result)
    changed={r['world'] for r in result if r['changed_controls']};gain=sorted(changed&set(score['new_over_accepted_and_both']))
    verdict=dict(changed_worlds=sorted(changed),verified_fixed_gains=gain,eligible=len(gain)>=2 and score['both_pose_coverage'] and score['maintained_both_repeats'])
    (out/'settled-verdict.json').write_text(json.dumps(verdict,indent=2));print(verdict)
if __name__=='__main__':main()
