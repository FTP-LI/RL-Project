"""Verify paired trajectories, then score contact and support on the solver clock."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PARENTS = {'full':'walk-sole-edge/final','half':'walk-rear-inner/final',
           'early':'walk-delay/final','original':'walk-load-transfer/candidate'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    rows = []
    checks = {}
    events = []
    for group, parent in PARENTS.items():
        archived, = (ROOT/'records/experiments'/parent/'1003-baseline').rglob('forward-trace.npz')
        new, = (args.runs/group).rglob('forward-trace.npz')
        with np.load(archived) as ref, np.load(new) as trace:
            assert set(ref.files) == set(trace.files)
            differences = {}
            for e,anchor in [(0,74 if group=='full' else 73),(1,55)]:
                changed = {}
                for name in ref.files:
                    a,b = ref[name],trace[name]
                    eq = (a[:,e]==b[:,e]).reshape(len(a),-1).all(axis=1)
                    if not eq.all():
                        changed[name] = int(np.flatnonzero(~eq)[0])+1
                assert min(changed.values(),default=101)>1, (group,e,'first sample')
                assert np.array_equal(ref['contact'][anchor-4:anchor+3,e],trace['contact'][anchor-4:anchor+3,e])
                if (group in ('full','half') and e==0) or (group=='original' and e==1):
                    assert min(changed.values(),default=101)>anchor
                differences[str(e)] = changed
            sensor = -trace['foot_force_world'][:,:,:,2]
        with (new.parent/'forward-substeps.csv').open() as stream:
            samples = list(csv.DictReader(stream))
        decimation = max(int(r['substep']) for r in samples)
        endpoint_errors = []
        for r in samples:
            if int(r['substep']) == decimation:
                i,e,f = int(r['step'])-1,int(r['env']),int(r['foot']=='right')
                endpoint_errors.append(abs(float(r['vertical_N'])-sensor[i,e,f]))
            rows.append(dict(group=group,**r))
        assert max(endpoint_errors) < 0.001, (group,max(endpoint_errors))
        checks[group] = dict(trace_fields_checked=len(ref.files),first_different_step_by_field=differences,substeps=decimation,
                             max_endpoint_force_difference_N=float(max(endpoint_errors)))
        for env, anchor in [(0,73),(1,55)]:
            foot = [r for r in samples if r['env']==str(env) and r['foot']=='right']
            # Locate the first upward 1N crossing near the archived touchdown.
            candidates = [i for i in range(1,len(foot)) if anchor-2<=int(foot[i]['step'])<=anchor+1
                          and float(foot[i-1]['vertical_N'])<1<=float(foot[i]['vertical_N'])]
            assert candidates,(group,env)
            i = candidates[0]
            j=i
            while j and int(foot[j-1]['pairs'])>0:
                j-=1
            z = next((r for r in foot[j:i+1] if int(r['penetrating'])), None)
            left = [r for r in samples if r['env']==str(env) and r['foot']=='left']
            assert left[i]['solve_end_ms']==foot[i]['solve_end_ms']
            after = left[i:i+12]  # sixty milliseconds, including the transfer sample
            air = next((r for r in after if int(r['pairs'])==0),None)
            events.append(dict(first_left_clear_after_ms=(float(air['solve_end_ms'])-float(foot[i]['solve_end_ms']) if air else None),
                left_at_transfer_N=float(left[i]['vertical_N']),
                left_below_1N_samples=sum(float(r['vertical_N'])<1 for r in after),
                left_no_pair_samples=sum(int(r['pairs'])==0 for r in after),group=group,env=env,pair_ms=float(foot[j]['solve_end_ms']),
                penetration_ms=float(z['solve_end_ms']) if z else None,
                first_1N_ms=float(foot[i]['solve_end_ms']),vertical_N=float(foot[i]['vertical_N'])))
    args.out.mkdir(parents=True,exist_ok=True)
    for name,values in [('substeps',rows),('events',events)]:
        with (args.out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)
    (args.out/'verification.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks))
    print(events)

if __name__ == '__main__':
    main()
