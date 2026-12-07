"""Recompute outcomes and both posture gates from the distributed per-scene results."""
from pathlib import Path
import csv
import json

OUT=Path(__file__).resolve().parents[2]/'records/reports/getup-self-contact-physical'


def main():
    with (OUT/'world-results.csv').open() as f:all_rows=list(csv.DictReader(f))
    decision=json.loads((OUT/'decision.json').read_bytes());roster=(152,176,223,297,404,428,439,677)
    sets=[];rates=[];touched=set()
    assert len(decision['role_order'])==4 and set(decision['role_order'])==set(decision['roles'])
    for role in decision['role_order']:
        stored=decision['roles'][role]
        rows=[r for r in all_rows if r['role']==role]
        assert sorted(int(r['world']) for r in rows)==list(range(896))
        assert all(int(r['complete'])==int(r['timely'])*int(r['terminal'])*int(r['roll_entry']) for r in rows)
        complete={int(r['world']) for r in rows if int(r['complete'])};sets.append(complete)
        assert len(complete)==stored['complete'] and sorted(complete.intersection(roster))==stored['fixed']
        touched.update(int(r['world']) for r in rows if int(r['path_applied']))
        gate={}
        for basis in ('requested','actual'):
            for pose,sub in stored['rates'][basis].items():
                group=[r for r in rows if r[basis]==pose]
                assert len(group)==sub['total']
                gate[basis,pose]=sum(int(r['timely']) for r in group)/len(group)
                assert gate[basis,pose]==sub['timely']/sub['total']
        rates.append(gate)
        print(role,len(complete),stored['fixed'])
    accepted,a,b,c=sets;basis0,first,second,cand=rates
    gains=(c-(a|b)).intersection(roster)
    assert sorted(gains)==decision['fixed_joint_gains'] and sorted(gains-accepted)==decision['new_over_accepted_and_both']
    assert touched==set().union(*[set(x) for x in decision['exposures_by_role'].values()])
    coverage=min(cand.values())>=.95
    maintained=all(cand[k]>=max(basis0[k],first[k],second[k]) for k in cand)
    assert (coverage,maintained)==(decision['both_pose_coverage'],decision['maintained_both_repeats'])
    assert (coverage and maintained and len((gains-accepted)&set(decision['exposed']))>=2)==decision['continue_training']
    print('Common new fixed scenes:',sorted(gains),'continue training:',decision['continue_training'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=OUT)
    OUT=parser.parse_args().report
    main()
