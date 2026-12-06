"""Compare the one-joint pulse with its parent for all six archived resets."""
import argparse
import json
import numpy as np
from pathlib import Path
from analyze_first_reference_step import BASE_HASH,load_run,matched_reset
from analyze_first_walk_comparison import write_csv
from analyze_baseline_forward_amplitude import swing_events
from check_second_switch import PARENT
from check_right_landing import touchdown
from check_landing_delay import motion


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('replay',type=Path)
    p.add_argument('report',type=Path)
    args=p.parse_args()
    results,checks=[],[]
    for seed in (1001,1002,1003):
        r,a,_=load_run(PARENT,seed,'baseline',BASE_HASH)
        q,b,folder=load_run(args.replay,seed,'baseline',BASE_HASH)
        delta=matched_reset(a,b,r,q)
        assert q['stance_load_probe']==r['stance_load_probe'] and q['first_step_probe']==r['first_step_probe']
        names=q['model_metadata']['joint_names'].split(',')
        expected=b['policy_joint_targets'].copy()
        start_end=q['first_step_probe']['duration_steps']
        j=names.index('left_knee')
        expected[:start_end,:,j]=a['requested_joint_targets'][:start_end,:,j]
        j=names.index('right_knee')
        expected[:,:,j]=a['requested_joint_targets'][:,:,j]
        mask=np.zeros((len(expected),2),bool)
        for step,ids in q['swing_pitch_steps']['forward']:
            mask[step-1,ids]=True
        expected[:,:,names.index('left_hip_pitch')]+=0.02*mask
        np.testing.assert_allclose(expected,b['requested_joint_targets'],atol=1e-7,rtol=0)
        assert not q['swing_pitch_steps']['stop']
        for e in (0,1):
            steps=np.flatnonzero(mask[:,e])+1
            assert not len(steps) or (len(steps)==4 and np.all(np.diff(steps)==1))
            for label,t in [('parent',a),('pulse',b)]:
                c=t['contact'][t['active'][:,e],e]
                anchor=touchdown(t,e)
                results.append(dict(seed=seed,env=e,group=label,trigger=(steps[0] if len(steps) and label=='pulse' else ''),
                    landing=anchor+1 if anchor is not None else None,confirmed_switch=swing_events(c)[2],
                    survived_steps=len(c),fell=int(t['fell_over'][:,e].any()),mean_vx=float(t['velocity'][:len(c),e,0].mean())))
        checks.append(dict(seed=seed,reset_delta=delta,applied=q['swing_pitch_steps']['forward']))
        if seed==1003:
            rows=[]
            for e in (0,1):
                for label,meta,t in [('parent',r,a),('pulse',q,b)]:
                    rows+= [dict(env=e,**row) for row in motion(meta,t,e,label)]
            write_csv(args.report/'control.csv',rows)
    write_csv(args.report/'outcomes.csv',results)
    (args.report/'checks.json').write_text(json.dumps(checks,indent=2))

if __name__=='__main__':
    main()
