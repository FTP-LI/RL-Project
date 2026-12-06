"""Replay original landing criteria on each fork using the common pre-roll history."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from review_nominal_skill_composition_handoff import replay
from review_roll_landing_net_progress import read_window
from test_roll_entry_knee_pulse import KEY,REPORT,ROLES,route
from roll_metrics import progress


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY]
    collection=route.ROOT/node['collection']
    raw=route.read(collection,node['collection_sha256'])
    folder=collection.parent;cfg=route.read(folder/'protocol.json')
    assert len(set(v['physical']['state_sha256'] for v in raw['roll_fork'].values()))==1
    assert len(set(v['controller_sha256'] for v in raw['roll_fork'].values()))==1
    controls=[]
    for role in ROLES:
        branch=raw['branches'][role]
        item,=[x for x in branch['boundaries'] if x['control']==600]
        f=folder/role/item['file'];assert route.sha(f)==item['sha256']
        with np.load(f) as z:controls.append(dict(z))
    base=controls[0]
    motor_rows=[]
    for role,trial in zip(ROLES[1:],controls[1:]):
        for key in ('actor_input','raw','previous_target','actual_target','mode','observed'):
            np.testing.assert_array_equal(base[key],trial[key])
        delta=abs(trial['motor']-base['motor'])
        for tick,value in enumerate(delta,1):
            motor_rows.append(dict(role=role,command=600,tick=tick,maximum_absolute_difference=float(value.max()),
                worlds_above_1e_minus6=int((value.max(axis=1)>1e-6).sum()),world103=float(value[103].max())))
    with (REPORT/'motor-repeat.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=motor_rows[0]);writer.writeheader();writer.writerows(motor_rows)
    first=raw['branches'][ROLES[0]]
    def tagged(branch,role):
        return [dict(a,file=str(folder/role/a['file'])) for a in branch['chunks']]
    common=[r for r in tagged(raw['prefix'],'shared')+tagged(first,ROLES[0]) if r['first']<=600]
    common[-1]=dict(common[-1],last=600)
    rows=[];totals={};eligibility=None
    with TemporaryDirectory() as temp:
        for role in ROLES:
            branch=raw['branches'][role]
            tail=[r for r in tagged(branch,role) if r['last']>600]
            if tail[0]['first']<601:
                old=tail[0];path=Path(temp)/(role+'.npz')
                assert route.sha(Path(old['file']))==old['sha256']
                with np.load(old['file'],allow_pickle=False) as z:
                    np.savez(path,**{k:z[k][601-old['first']:] for k in z.files})
                tail[0]=dict(old,first=601,file=str(path),sha256=route.sha(path))
            _,entered,landed,reason,peak,_=replay(cfg,folder,dict(chunks=common+tail))
            admitted=np.isin(np.arange(896),branch['command_entry_worlds'])
            assert np.all(~admitted|landed)
            with np.load(folder/role/'knee-target.npz') as f:
                active=f['rolling'];delta=f['after']-f['before']
            if eligibility is None:eligibility=active
            np.testing.assert_array_equal(eligibility,active)
            assert not delta[~active].any()
            if role==ROLES[-1]:
                assert np.all(delta[active]<=0) and delta[103]<-.047
            else:assert not delta.any()
            totals[role]=dict(rolls=int(entered.sum()),landed=int(landed.sum()),admission=branch['command_admission'],
                              pulse_applied=int((abs(delta)>.0001).sum()))
            for w in range(len(landed)):
                rows.append(dict(role=role,world=w,target_delta_rad=float(delta[w]),roll_entered=int(entered[w]),
                                 peak_supported_deg=float(peak[1,w]),landed=int(landed[w]),admitted=int(admitted[w]),roll_outcome=str(reason[w])))
    with (REPORT/'world-results.csv').open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    by={r:{x['world'] for x in rows if x['role']==r and x['landed']} for r in ROLES}
    a,b,c=map(by.get,ROLES)
    result=dict(protocol_sha256=route.sha(folder/'protocol.json'),collection_sha256=route.sha(collection),roles=totals,
                both_controls_missed_after_entry=sorted(set(np.flatnonzero(eligibility).tolist())-(a|b)),reference_disagreement=sorted(a^b),new_landings_vs_both=sorted(c-(a|b)),lost_landings_vs_both=sorted((a&b)-c),
                focused=[r for r in rows if r['world'] in (103,874)],reserved_seed_used=False,learning_updates=0)
    target_new=103 in c-(a|b)
    score=totals[ROLES[-1]]
    result['admission_checks']=dict(scene103_recovered_against_both=target_new,scene874_kept=874 in c,
        at_least_best_reference_landing=score['landed']>=max(len(a),len(b)),
        all_command_entry_counts_at_least_122=min(score['admission'].values())>=122)
    result['original_route_still_reachable']=(score['landed']>=812 and sum(score['admission'].values())>=852 and min(score['admission'].values())>=122)
    route.write(REPORT/'decision.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
