"""Check actual equal-duration timing changes, two reference repetitions and original roll gates."""
import csv
import numpy as np
from review_nominal_skill_composition_handoff import replay
from review_roll_landing_net_progress import read_window
from analyze_midroll_neck_response import write_csv
from test_roll_neck_pulse_timing import KEY,REPORT,ROLES,dev


def main():
    node=dev.read(dev.PROJECT)['goal_execution'][KEY];src=dev.ROOT/node['collection']
    raw=dev.read(src,node['collection_sha256']);folder=src.parent;cfg=dev.read(folder/'protocol.json')
    assert all(v==raw['roll_fork'][ROLES[0]] for v in raw['roll_fork'].values())
    def chunks(name,arm):
        return [dict(x,file=name+'/'+x['file']) for x in arm['chunks']]
    prefix=[x for x in chunks('shared',raw['prefix'])+chunks(ROLES[0],raw['branches'][ROLES[0]]) if x['last']<=600]
    assert prefix[-1]['last']==600
    groups={w:k for k,v in cfg['seven_command']['groups'].items() for w in v}
    joint=raw['qpos_joint_addresses'][cfg['walking']['joint_names'].index('neck_pitch')]
    info={};rows=[];series=[];success=[]
    for role in ROLES:
        b=raw['branches'][role];tail=[x for x in chunks(role,b) if x['first']>600];assert tail[0]['first']==601
        _,entered,landed,reason,peak,_=replay(cfg,folder,dict(chunks=prefix+tail))
        gained=set(np.flatnonzero(landed).tolist());success.append(gained)
        path=folder/role/'neck-timing.npz';assert dev.sha(path)==b['timing_sha256']
        with np.load(path) as z:steps=z['controls'];delta=z['delta_rad'];mask=z['active']
        observed=list(steps[np.max(delta,axis=1)>.019]);start=cfg['neck_timing']['first_by_role'][role]
        assert observed==list(range(start,start+5)) and np.all(delta[~mask]==0) and 0<=delta.min()<=delta.max()<.02001
        tr=read_window(folder,dict(prefix=raw['prefix'],role=role,branch=b),np.arange(896),624,635,
            ('qpos','ground_contact','head_contact','head_penetration_m'))
        admitted=set(b['command_entry_worlds']);assert admitted<=gained
        info[role]=dict(sent_controls=[int(v) for v in observed],touched=int((delta>0).any(0).sum()),rolls=int(entered.sum()),landed=len(gained),
            admission=b['command_admission'],worst_head_penetration_480_700ms_mm=float(1000*tr['head_penetration_m'][:,entered].max()))
        for w in range(896):
            rows.append(dict(role=role,world=w,command=groups[w],roll_entered=int(entered[w]),landed=int(landed[w]),admitted=int(w in admitted),
                peak_supported_deg=float(peak[1,w]),outcome=reason[w],head_540=int(tr['head_contact'][3,w]),head_580=int(tr['head_contact'][5,w]),
                neck_540_rad=float(tr['qpos'][3,w,joint]),neck_580_rad=float(tr['qpos'][5,w,joint])))
        for j in range(12):
            series.append(dict(role=role,ms=(624+j-600)*20,rolling_worlds=int(entered.sum()),mean_neck_rad=float(tr['qpos'][j,entered,joint].mean()),
                head_contact=int(tr['head_contact'][j,entered].sum()),ground_contact=int(tr['ground_contact'][j,entered].sum()),
                scene777_neck_rad=float(tr['qpos'][j,777,joint]),scene777_ground=int(tr['ground_contact'][j,777]),scene777_head=int(tr['head_contact'][j,777])))
    a,b,c=success;last=info[ROLES[-1]]
    write_csv(REPORT/'world-results.csv',rows);write_csv(REPORT/'response.csv',series)
    result=dict(roles=info,collection_sha256=dev.sha(src),protocol_sha256=dev.sha(folder/'protocol.json'),
        original_route_still_reachable=len(c)>=812 and min(last['admission'].values())>=122 and sum(last['admission'].values())>=852,
        new_landings_vs_both=sorted(c-(a|b)),lost_landings_vs_both=sorted((a&b)-c),development_seed=1257,reserved_seed_used=False,learning_updates=0)
    dev.write(REPORT/'decision.json',result);print(result,flush=True)

if __name__=='__main__':main()
