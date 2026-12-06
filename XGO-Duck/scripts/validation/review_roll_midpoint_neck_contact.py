"""Review original roll gates, sent neck offsets and real contact at the frozen horizon."""
import csv
import numpy as np
from test_roll_midpoint_neck_contact import KEY,ROLES,REPORT,route
from review_nominal_skill_composition_handoff import replay
from review_roll_landing_net_progress import read_window


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];source=route.ROOT/node['collection']
    raw=route.read(source,node['collection_sha256']);folder=source.parent;cfg=route.read(folder/'protocol.json')
    fork=raw['roll_fork'][ROLES[0]]
    assert all(raw['roll_fork'][r]==fork for r in ROLES)
    def chunks(name,arm):
        return [dict(v,file=name+'/'+v['file']) for v in arm['chunks']]
    first=chunks('shared',raw['prefix'])+chunks(ROLES[0],raw['branches'][ROLES[0]])
    prefix=[x for x in first if x['last']<=600];assert prefix[-1]['last']==600
    i=cfg['walking']['joint_names'].index('neck_pitch')
    groups={w:name for name,ids in cfg['seven_command']['groups'].items() for w in ids}
    assert len(groups)==896
    rows=[];info={};landings=[]
    for role in ROLES:
        arm=raw['branches'][role];tail=[x for x in chunks(role,arm) if x['first']>600]
        assert tail[0]['first']==601
        _,entered,landed,why,angles,_=replay(cfg,folder,dict(chunks=prefix+tail))
        world=np.arange(len(entered));tr=read_window(folder,dict(prefix=raw['prefix'],role=role,branch=arm),world,626,640,
                    ('qpos','head_penetration_m','head_contact','ground_contact','roll_phase'))
        a=folder/role/'neck-target.npz';assert route.sha(a)==arm['neck_target_sha256']
        with np.load(a) as z:
            delta=z['after']-z['before'];active=z['rolling'];assert list(z['controls'])==list(range(627,632))
        assert np.all(delta[~active]==0)
        if role!=ROLES[-1]:assert np.all(delta==0)
        else:assert np.all(delta[active]>=0) and np.all(delta[active]<=.02001) and delta.max()>.019
        # Trace frame 629 is the boundary 580 ms after the request; frame 632 is 640 ms.
        during=slice(629-626,633-626)
        head=tr['head_contact'][during].sum(axis=0);depth=tr['head_penetration_m'].max(axis=0)
        angle=tr['qpos'][632-626,:,raw['qpos_joint_addresses'][i]]
        admitted=set(arm['command_entry_worlds'])
        for w in world:
            rows.append(dict(role=role,world=int(w),command=groups[int(w)],command_admitted=int(w in admitted),entered=int(entered[w]),landed=int(landed[w]),roll_result=str(why[w]),
                peak_supported_deg=float(angles[1,w]),applied_ticks=int((delta[:,w]>.00001).sum()),
                head_contact_frames_580_640ms=int(head[w]),max_head_penetration_520_800ms_mm=float(1000*depth[w]),
                neck_angle_at_640ms_rad=float(angle[w])))
        info[role]=dict(rolls=int(entered.sum()),landed=int(landed.sum()),admission=arm['command_admission'],
            offset_worlds=int((delta>.00001).any(axis=0).sum()),head_contact_frames_580_640ms=int(head[entered].sum()),
            head_penetration_520_800ms_max_mm=float(1000*max(depth[entered])))
        landings.append(set(world[landed].tolist()))
    with (REPORT/'world-results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    a,b,c=landings;score=info[ROLES[-1]]
    decision=dict(collection_sha256=route.sha(source),protocol_sha256=route.sha(folder/'protocol.json'),roles=info,
        new_landings_vs_both=sorted(c-(a|b)),lost_landings_vs_both=sorted((a&b)-c),
        original_route_still_reachable=score['landed']>=812 and min(score['admission'].values())>=122 and sum(score['admission'].values())>=852,
        development_seed=1257,reserved_seed_used=False,learning_updates=0)
    route.write(REPORT/'decision.json',decision)
    print(decision,flush=True)

if __name__=='__main__':main()
