"""Recompute the reported counts using only downloaded tables and Python's standard library."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'records/reports/roll-midpoint-neck-contact'


def read(name):
    with (REPORT/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def main():
    decision=json.loads((REPORT/'decision.json').read_bytes())
    response=json.loads((REPORT/'response.json').read_bytes())
    outcomes=read('world-results.csv');cases=read('previous-head-cases.csv')
    roles=list(decision['roles']);outcome_sets=[];displacements=[]
    for role in roles:
        sample=[r for r in outcomes if r['role']==role];metrics=decision['roles'][role]
        assert len(sample)==896 and {int(r['world']) for r in sample}==set(range(896))
        passed={int(r['world']) for r in sample if int(r['landed'])}
        outcome_sets.append(passed)
        assert len(passed)==metrics['landed']
        assert sum(int(r['entered']) for r in sample)==metrics['rolls']
        assert sum(int(r['applied_ticks'])>0 for r in sample)==metrics['offset_worlds']
        for command,expected in metrics['admission'].items():
            assigned=[r for r in sample if r['command']==command]
            assert len(assigned)==128 and sum(int(r['command_admitted']) for r in assigned)==expected
            assert all(not int(r['command_admitted']) or int(r['landed']) for r in assigned)
        chosen={int(r['world']):r for r in cases if r['role']==role}
        assert len(chosen)==22 and set(chosen)==set(response['previous_cases'])
        displacements.append([float(chosen[w]['neck_change_540_640ms_rad']) for w in response['previous_cases']])
        assert sum(int(r['head_at_prior_event']) for r in chosen.values())==response['roles'][role]['head_at_previous_event']
        print(role,'landed',len(passed),'lowest command admission',min(metrics['admission'].values()))
    a,b,c=outcome_sets
    assert sorted(c-(a|b))==decision['new_landings_vs_both'] and sorted((a&b)-c)==decision['lost_landings_vs_both']
    effect=median(z-(x+y)/2 for x,y,z in zip(*displacements))
    assert abs(effect-response['median_delta_neck_response_rad'])<1e-7
    last=decision['roles'][roles[-1]]
    reachable=len(c)>=812 and sum(last['admission'].values())>=852 and min(last['admission'].values())>=122
    assert reachable==decision['original_route_still_reachable']
    print(f'Median measured neck response: {effect:+.5f} rad')
    print('Reachable at command entry:',reachable)

if __name__=='__main__':main()
