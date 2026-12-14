"""Build a compact verified record from the actual arms, including the archived prefix."""
from review_standing_transfer_repeatability import ROOT,verified,read,window,motor
import numpy as np
project=read(ROOT/'project.json')['goal_execution']
out=ROOT/'records/reports/handoff-path-origin'
cfg=read(ROOT/project['handoff_path_origin']['protocol'])
def ledger(key):
    node=project[key]
    f=verified(ROOT/node['collection'],node['collection_sha256'])
    return f.parent,read(f)
old,archive=ledger('rise_nominal_reserve')
focus=cfg['rise_worlds']
prefix=window(old/'selected-first',archive['branches']['selected-first'],101,175)
fields={k:[] for k in ['qpos','qvel','head_contact','original_feet','angular_velocity','command','obs','path','advance']}
for i,tag in enumerate(cfg['roles']):
    sub,log=ledger('support_delay_route' if i else 'rise_support_delay')
    role=tag if i else 'support-delay'
    f=sub/role;branch=log['branches'][role]
    assert log['qpos_joint_addresses']==list(range(7,21))
    a=window(f,branch,101 if i else 176,430)
    for k in ['qpos','qvel','head_contact','original_feet','angular_velocity']:
        arr=a[k][:,focus] if i else np.concatenate([prefix[k][:,focus],a[k][:,focus]])
        fields[k].append(arr)
    act,obs=motor(f,branch)
    fields['command'].append(act[75:331,focus])
    fields['obs'].append(obs[75:331,focus,:6])
    folder=f/'pivot-journal'
    journal=read(verified(folder/'dwell-events.json',branch['dwell_events_sha256' if i else 'dwell-events.json']))
    selections=read(verified(folder/'measured-selection.json',branch['measured-selection.json']))
    paths=[];advances=[]
    for j,w in enumerate(focus):
        meta,=[v for v in selections if v['world']==w]
        source=folder/f'measured-path-{w}.npz'
        if 'path_sha256' in meta:verified(source,meta['path_sha256'])
        with np.load(source) as z:plan=z['planned_qpos']
        np.testing.assert_allclose(plan[0],arr0:=fields['qpos'][-1][74,j],atol=1e-7,rtol=0)
        paths.append(plan)
        advances.append([(x['control'],x['skip']) for x in journal[str(w)] if x['skip']])
        print(tag,w,meta['anchor'],meta['base_controls'],advances[-1])
    fields['path'].append(np.stack(paths,axis=1));fields['advance'].append(advances)
np.savez_compressed(out/'signals.npz',**{k:np.stack(z) for k,z in fields.items() if k!='advance'},roles=cfg['roles'],worlds=focus)
