"""Quantify which full-route command deficits the fixed getup roster could possibly recover."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from check_getup_rebound import FIXED


def main():
    nodes=json.loads((ROOT/'project.json').read_bytes())['goal_execution'];groups_out=[];common=[]
    stages=['getup_guidance_full_route','neck_contact_full_route'];q_initial=None
    for stage in stages:
        n=nodes[stage];f=checked(ROOT/n['collection'],n['collection_sha256']);c=json.loads(f.read_bytes())
        cfg=json.loads(checked(f.parent/'protocol.json',c['protocol_sha256']).read_bytes())
        assert cfg['environment']['seed']==1257 and cfg['composition']['foot_friction']==.8
        with np.load(checked(f.parent/'initial.npz',c['initial_sha256'])) as z:initial=z['qpos']
        if q_initial is None:q_initial=initial
        else:np.testing.assert_array_equal(initial,q_initial)
        repeats={}
        for role,b in c['branches'].items():
            part=next(x for x in b['chunks'] if x['first']<=600<=x['last'])
            with np.load(checked(f.parent/role/part['file'],part['sha256'])) as z:
                i=600-part['first'];started=set(np.flatnonzero((z['mode'][i]==1)&(z['roll_phase'][i]==1)).tolist())
            admitted=set(b['command_entry_worlds']);assert admitted<=started
            repeats[role]=(started,admitted)
            for cmd,ids in cfg['seven_command']['groups'].items():
                group=set(ids);assert len(group)==128
                unable=group-started;rolling=(group&started)-admitted
                fixed=unable.intersection(FIXED);count=len(group&admitted)
                assert count==b['command_admission'][cmd] and len(unable)+len(rolling)+count==128
                groups_out.append(dict(stage=stage,role=role,command=cmd,admitted=count,needed=max(0,122-count),
                    missing_before_roll=len(unable),missing_after_roll_start=len(rolling),fixed_only_before_roll=len(fixed),
                    fixed_ids=' '.join(map(str,sorted(fixed))),optimistic_admission=count+len(fixed),
                    still_needed_if_all_fixed_rolls_pass=max(0,122-count-len(fixed))))
        (s1,a1),(s2,a2)=repeats.values()
        for w in sorted((s1-a1)&(s2-a2)):
            cmd=next(cmd for cmd,ids in cfg['seven_command']['groups'].items() if w in ids)
            common.append(dict(stage=stage,world=w,command=cmd,fixed_getup=int(w in FIXED)))
    out=ROOT/'records/reports/full-route-admission-review';out.mkdir(exist_ok=True)
    write_rows(out/'command-deficits.csv',groups_out);write_rows(out/'repeated-roll-losses.csv',common)
if __name__=='__main__':main()
