"""Replay the fixed roll score and verify which frozen actor produced each first-step command."""
import csv
import numpy as np
import onnxruntime as ort
from review_nominal_skill_composition_handoff import replay
from test_supine_roll_actor import KEY,PLAN,REPORT,ROLES,route

def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY]
    file=route.ROOT/node['collection'];col=route.read(file,node['collection_sha256']);folder=file.parent
    cfg=route.read(PLAN,col['protocol_sha256'])
    assert cfg==route.read(folder/'protocol.json') and col['status']=='collected'
    assert len({p['physical']['state_sha256'] for p in col['roll_fork'].values()})==1
    assert len({p['controller_sha256'] for p in col['roll_fork'].values()})==1
    assert all(p['physical']['counters']==[600,3000] for p in col['roll_fork'].values())
    def load_np(path,digest,field):
        assert route.sha(path)==digest
        with np.load(path) as z:return z[field]
    pose=load_np(folder/'release-poses.npz',col['release_sha256'],'poses')
    journal=load_np(folder/'actor-routing.npz',col['actor_routing_sha256'],'rows')
    assert np.array_equal(journal['official'],pose[journal['world']]=='supine')
    def parts(role,src):
        return [dict(x,file=str(folder/role/x['file'])) for x in src['chunks']]
    first=col['branches'][ROLES[0]]
    common=parts('shared',col['prefix'])+[x for x in parts(ROLES[0],first) if x['last']<=600]
    assert common[-1]['last']==600
    sessions=[]
    for slot in ('trained-solved-load-roll','official-forward-roll'):
        src=cfg['models'][slot];p=route.ROOT/src['model'];assert route.sha(p)==src['model_sha256']
        opt=ort.SessionOptions();opt.intra_op_num_threads=1
        sessions.append(ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider']))
    def policy(s,inputs):
        key=s.get_inputs()[0].name
        return np.stack([s.run(None,{key:x[None]})[0][0] for x in inputs])
    rows=[];totals={};effects={};actions={}
    for role,br in col['branches'].items():
        seg=common+[x for x in parts(role,br) if x['first']>600]
        assert seg[len(common)]['first']==601
        _,entered,landed,reasons,_,_=replay(cfg,folder,dict(chunks=seg))
        at_entry='command_entry_worlds' in br
        arrived=np.isin(np.arange(896),br.get('command_entry_worlds',[]))
        assert np.all(~arrived|landed)
        b=next(x for x in br['boundaries'] if x['control']==600)
        path=folder/role/b['file'];assert route.sha(path)==b['sha256']
        with np.load(path) as z:
            ids=np.flatnonzero(z['mode']==3);inputs=z['actor_input'][ids];raw=z['raw'][ids]
            if role==ROLES[0]:shared=inputs
            else:np.testing.assert_array_equal(shared,inputs)
            assert np.array_equal(np.flatnonzero(entered),ids)
            actions[role]=(raw.copy(),z['actual_target'][ids].copy(),z['motor'][:,ids].copy())
            chosen=(pose[ids]=='supine')&(role==ROLES[-1])
            if role!=ROLES[0]:
                baseline=actions[ROLES[0]]
                np.testing.assert_array_equal(raw[~chosen],baseline[0][~chosen])
                np.testing.assert_array_equal(z['actual_target'][ids][~chosen],baseline[1][~chosen])
            if role==ROLES[-1]:
                log=journal[journal['control']==600];assert np.array_equal(log['world'],ids)
                np.testing.assert_array_equal(log['official'],chosen)
            expected=policy(sessions[0],inputs)
            if chosen.any():expected[chosen]=policy(sessions[1],inputs[chosen])
            peak=float(np.max(np.abs(raw-expected)));assert peak<1e-4,peak
        totals[role]=dict(entered=int(entered.sum()),official_entry=int(chosen.sum()),landed=int(landed.sum()),
            admission=br.get('command_admission'),total_admission=int(arrived.sum()) if at_entry else None,first_raw_readback_error=peak)
        effects[role]=landed
        for w in range(896):
            rows.append(dict(role=role,world=w,actual_pose=pose[w],entered=int(entered[w]),landed=int(landed[w]),
                admitted=int(arrived[w]) if at_entry else None,reason=reasons[w]))
    stats=[]
    for role in ROLES[1:]:
        for mask_name,mask in [('supine',pose[ids]=='supine'),('other',pose[ids]!='supine')]:
            for j,name in enumerate(cfg['walking']['joint_names']):
                base_raw,base_target,base_motor=actions[ROLES[0]]
                raw,target,motor=actions[role]
                raw_delta=raw[mask,j]-base_raw[mask,j]
                target_delta=target[mask,j]-base_target[mask,j]
                motor_delta=motor[:,mask,j]-base_motor[:,mask,j]
                stats.append(dict(role=role,cohort=mask_name,joint=name,worlds=int(mask.sum()),
                    mean_signed_raw=float(np.mean(raw_delta)),mean_absolute_raw=float(np.mean(abs(raw_delta))),
                    mean_signed_target_rad=float(np.mean(target_delta)),mean_absolute_target_rad=float(np.mean(abs(target_delta))),
                    max_target_rad=float(np.max(abs(target_delta))),worlds_above_1e_minus4=int(np.sum(abs(target_delta)>1e-4)),
                    first_tick_mean_abs_motor_ctrl=float(np.mean(abs(motor_delta[0])))))
    with (REPORT/'entry-action-effects.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=stats[0]);writer.writeheader();writer.writerows(stats)
    with (REPORT/'world-results.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    a,b,c=[effects[r] for r in ROLES]
    gain=np.flatnonzero(c&~a&~b);loss=np.flatnonzero(a&b&~c)
    cohort=pose=='supine'
    s=totals[ROLES[-1]];reachable=s['admission'] is not None and s['landed']>=812 and s['total_admission']>=852 and min(s['admission'].values())>=122
    qualifies=reachable and int(np.sum(c&cohort))>=max(int(np.sum(a&cohort)),int(np.sum(b&cohort)))
    out=dict(roles=totals,gains=gain.tolist(),losses=loss.tolist(),supine_gains=gain[cohort[gain]].tolist(),
        supine_losses=loss[cohort[loss]].tolist(),route_reachable=reachable,confirm_full_route=qualifies,
        learning_updates=col['learning_updates'],reserved_seed_used=col['reserved_seed_used'])
    route.write(REPORT/'decision.json',out)
    # A small, real input set lets a fresh checkout replay the actual network switch on CPU.
    chosen=[]
    for options in (out['supine_gains'],out['supine_losses'],ids[pose[ids]=='supine'].tolist(),
                    ids[pose[ids]!='supine'].tolist()):
        if options:
            w=options[0]
            if w not in chosen:chosen.append(w)
    index=np.searchsorted(ids,chosen)
    assert np.array_equal(ids[index],chosen)
    np.savez_compressed(REPORT/'first-roll-inputs.npz',world=np.array(chosen),pose=pose[chosen],
        observation=shared[index],reference_raw=actions[ROLES[0]][0][index],candidate_raw=actions[ROLES[-1]][0][index],
        reference_target=actions[ROLES[0]][1][index],candidate_target=actions[ROLES[-1]][1][index])
    print(out,flush=True)

if __name__=='__main__':main()
