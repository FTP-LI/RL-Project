"""Replay saved observations, check controller memory and isolate one knee input."""
from pathlib import Path
import hashlib,sys,csv,json,io
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-history-switch'
ref=out.parent/'rise-wait-floor'
def read(f):return json.loads(f.read_bytes())
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
    return f
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
roster=list(csv.DictReader((ref/'worlds.csv').open()))
roles=['selected-first','selected-repeat','support-a','support-b','floor-a','floor-b']
fixed=sorted(set(int(x['world']) for x in roster if int(x['fixed'])))
assert fixed==[152,176,223,297,404,428,439,677]
idx={(x['role'],int(x['world'])):x for x in roster}
if '--export' in sys.argv:
    from getup_value_bootstrap import td
    from getup_live_measured_shift import guarded_actor
    import torch
    torch.set_num_threads(1)
    spec=read(root/'configs/experiments/rise_history_switch.json')
    for name,h in spec['sources'].items():check(root/name,h)
    plan=read(root/spec['source_plan'])
    m=plan['models']['stand-and-base']
    check(root/m['model'],m['model_sha256'])
    actor=guarded_actor(m,'cpu')
    home=np.array(plan['environment']['model_home'],np.float32)
    stand=np.array(plan['policy_home']['stand-and-base'],np.float32)
    limits=np.array(plan['environment']['joint_limits'],np.float32)
    src=root/plan['record'];branches=read(src/'collection.json')['branches']
    entries=[];all_inputs=[];ids=[]
    for role in roles:
        branch=branches[role];folder=src/role;j=folder/'pivot-journal'
        traces=read(check(j/'support.json',branch['support.json']))['traces']
        events=read(check(j/'dwell-events.json',branch['dwell-events.json']))
        with np.load(check(folder/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
            obs=z['actor_input'][230:301]
            actual=z['actual_target'][230:301]
        for world in sorted(int(w) for w,items in traces.items() if any(r['active'] for r in items)):
            if world not in [167,223,297,346,352,439,465,677]:continue
            v=idx[role,world];k=int(v['entry'])
            tr={x['k']:x for x in traces[str(world)]}
            assert k==min(i for i,x in tr.items() if x['active'])
            switches={e['control'] for e in events[str(world)] if e['knees']}
            inputs=[];items=[]
            for t in range(k,k+31):
                row=tr[t];prev=np.float32(row['previous'])
                np.testing.assert_allclose(actual[t-330,world],row['sent'],atol=2e-5,rtol=0)
                x=obs[t-330,world].copy()
                x[6:20]+=home-stand;x[48:]=0
                h=np.float32(tr[t-1]['history'])
                x[34:48]=h
                if t in switches:x[[37,46]]=prev[[3,12]]-stand[[3,12]]
                variants=np.stack([x]*3)
                # Replace only left knee in the actor's history. Other 60 inputs stay fixed.
                variants[1,37]=(x[37]+h[3])*.5
                variants[2,37]=h[3]
                inputs.append(variants)
                items.append(dict(history=row['history'],sent=row['sent'],prev=prev,switched=t in switches))
            ids.append([roles.index(role),world,k])
            entries.append({key:np.array([x[key] for x in items],np.float32) for key in items[0]})
            all_inputs.append(inputs)
    assert len(entries)==48
    inputs=np.stack(all_inputs)
    with torch.inference_mode():
        predictions=actor(td('actor',torch.from_numpy(inputs.reshape(-1,61)))).numpy().reshape(48,31,3,14)
    packet={key:np.stack([a[key] for a in entries]) for key in entries[0]}
    err=np.max(abs(predictions[:,:,0]-packet['history']),axis=2)
    print('Largest output difference',err.max(),np.unravel_index(err.argmax(),err.shape))
    np.testing.assert_allclose(predictions[:,:,0],packet['history'],atol=2e-5,rtol=0)
    np.savez_compressed(out/'inputs.npz',ids=ids,stand=stand,limits=limits,inputs=inputs[:,:,0],pred=predictions,**packet)
with np.load(out/'inputs.npz') as z:packet=dict(z)
stand,limits=packet['stand'],packet['limits']
history=packet['history'];pred=packet['pred']
assert pred.shape==(48,31,3,14) and history.shape==(48,31,14)
np.testing.assert_allclose(pred[:,:,0],history,atol=2e-5,rtol=0)
assert np.isfinite(pred).all()
with np.load(out.parent/'rise-knee-ankle-entry/excerpt.npz') as z:refdata=dict(z)
seen={};detail=[];summary=[]
for i,(m,w,k) in enumerate(packet['ids']):
    role=roles[m];v=idx[role,w]
    assert k==int(v['entry']) and (role,w) not in seen
    sent,prev=packet['sent'][i],packet['prev'][i]
    np.testing.assert_allclose(prev[1:],sent[:-1],atol=2e-5,rtol=0)
    np.testing.assert_allclose(sent,refdata['target'][list(refdata['roles']).index(role),k-330:k-299,list(refdata['worlds']).index(w)],atol=2e-5,rtol=0)
    gap=abs(history[i]+stand-sent)
    switches=[];caps=[];rises=[]
    for n in range(31):
        h=history[i,n-1].copy() if n else np.zeros(14,np.float32)
        use=n>=27 and (np.diff(gap[n-3:n][:,[3,12]],axis=0)>.04).all(axis=0).any()
        assert bool(packet['switched'][i,n])==bool(use)
        if use:h[[3,12]]=prev[n,[3,12]]-stand[[3,12]]
        np.testing.assert_allclose(h,packet['inputs'][i,n,34:48],atol=2e-5,rtol=0)
        if n<24:continue
        raw=pred[i,n]+stand
        delta=np.clip(np.clip(raw,*limits.T)-prev[n],-.04,.04)
        # Right hip pitch has a separate post-policy correction.
        fields=[j for j in range(14) if j!=11]
        np.testing.assert_allclose(delta[0,fields],(sent[n]-prev[n])[fields],atol=2e-5,rtol=0)
        if use:switches.append(n)
        if n>=25 and abs(sent[n,0]-prev[n,0])>=.04-2e-6:caps.append(n)
        if n>=25 and gap[n,3]-gap[n-1,3]>.04:rises.append(n)
        vals=dict(role=role,world=w,fixed=v['fixed'],terminal=v['terminal'],entry=k,k=k+n,n=n,
                   sent_history=int(use),cap=int(n in caps),growth=int(n in rises),
                   ask=float(stand[3]+history[i,n,3]),sent=float(sent[n,3]),gap=float(gap[n,3]),
                   right_gap=float(gap[n,12]),history_left=float(h[3]))
        for j,label in enumerate(('original','half','unchanged')):
            vals.update({label+'_'+key:float(x) for key,x in dict(yaw=delta[j,0],right_yaw=delta[j,9],
                request=raw[j,0]-prev[n,0],knee_gap=abs(raw[j,3]-prev[n,3]-delta[j,3]),right_gap=abs(raw[j,12]-prev[n,12]-delta[j,12])).items()})
        detail.append(vals)
    result=dict(role=role,world=w,fixed=int(v['fixed']),terminal=int(v['terminal']),entry=k,
        first_growth=min(rises,default=''),first_cap=min(caps,default=''),first_switch=min(switches,default=''),
        all_switches=' '.join(map(str,switches)))
    seen[role,w]=result;summary.append(result)
assert len(seen)==48 and len(detail)==336
roster_rows=[]
for role in roles:
    for w in fixed:
        if (role,w) in seen:roster_rows.append(seen[role,w]);continue
        v=idx[role,w];assert not v['entry']
        roster_rows.append(dict.fromkeys(summary[0],'')|dict(role=role,world=w,fixed=1,terminal=int(v['terminal'])))
assert len(roster_rows)==48
emit('summary',summary);emit('roster',roster_rows);emit('detail',detail)
first=[v for v in detail if v['n']==seen[v['role'],v['world']]['first_switch']]
emit('first',first)
print('Verified 48 roster records, 48 entry sequences, 1488 policy outputs, 336 aligned commands and',len(first),'first switches')
