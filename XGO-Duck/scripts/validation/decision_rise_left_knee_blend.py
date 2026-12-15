"""Rebuild the first two commands and score the four matched restores."""
from pathlib import Path
import hashlib,csv,sys,json,io
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-left-knee-blend'
meta=json.loads((out/'receipt.json').read_bytes())
cfg=json.loads((root/'configs/experiments/rise_left_knee_blend.json').read_bytes())
stand=np.float32(meta['stand']);lo,hi=np.float32(meta['limits']).T
with (out.parent/'rise-history-switch/roster.csv').open() as f:
    fixed={int(x['world']) for x in csv.DictReader(f)}
assert fixed=={152,176,223,297,404,428,439,677}
with (out/'summary.csv').open() as f:
    scores={(v['tag'],v['arm']):v for v in csv.DictReader(f)}
if '--export' in sys.argv:
    import torch
    from getup_value_bootstrap import td
    from getup_live_measured_shift import guarded_actor
    torch.set_num_threads(1)
    plan=json.loads((root/cfg['source_plan']).read_bytes())
    m=plan['models']['stand-and-base']
    assert hashlib.sha256((root/m['model']).read_bytes()).hexdigest()==m['model_sha256']
    actor=guarded_actor(m,'cpu')
    home=np.float32(plan['environment']['model_home'])
else:
    with np.load(out/'actor.npz') as a:home=a['home'];output=a['output'];obs=a['inputs']
items=[];pred=[];receipt=[];gains=[];lost=[];triggers=[];trials=[]
for tag in cfg['tags']:
    path=out/(tag+'.npz');snap=meta['snapshots'][tag]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(path) as a:z=dict(a)
    for j,arm in enumerate(meta['order']):
        row=scores[tag,arm]
        change=bool(int(row['trigger']))
        requests=z['pre_policy'][-3:].copy()
        targets=z['pre_target'][-3:].copy()
        for step in range(2):
            x=z['obs'][j,step].copy()
            x[6:20]+=home-stand;x[48:]=0
            x[34:48]=requests[-1]
            gap=abs(stand+requests-targets)
            switch=bool((np.diff(gap[:,[3,12]],axis=0)>.04).all(axis=0).any())
            if step==0:assert switch==snap['switched']
            if switch:x[[37,46]]=z['prev'][j,step,[3,12]]-stand[[3,12]]
            if step==0 and change:
                assert switch
                x[37]=x[37]+.5*(float(requests[-1,3])-float(x[37]))
            if step==0:
                if j==0:normal=x.copy()
                assert np.flatnonzero(normal!=x).tolist()==([37] if change else [])
            if '--export' in sys.argv:
                with torch.inference_mode():
                    a=actor(td('actor',torch.from_numpy(x[None])))[0].numpy()
            else:
                np.testing.assert_array_equal(obs[len(items)],x)
                a=output[len(items)]
            items.append(x);pred.append(a)
            np.testing.assert_allclose(a,z['policy'][j,step],rtol=0,atol=2e-5)
            prior=z['prev'][j,step]
            target=prior+np.clip(np.clip(stand+a,lo,hi)-prior,-.04,.04)
            # Existing damping modifies only right hip pitch. Reapply it from recorded sensors.
            if not z['head'][j,step] and z['loads'][j,step,1:].min()>=.10:
                o=z['obs'][j,step]
                rate=(-o[5]*o[1]+o[4]*o[2])/max(1e-6,np.hypot(o[4],o[5]))
                dest=np.clip(target[11]-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0.)),lo[11],hi[11])
                target[11]=prior[11]+np.clip(dest-prior[11],-.04,.04)
            np.testing.assert_allclose(target,z['received'][j,step],atol=2e-5,rtol=0)
            receipt.append(dict(tag=tag,arm=arm,k=snap['clock']+step,normal_switch=int(switch),modified=int(step==0 and change),
                knee_input=float(x[37]),prev_ask=float(requests[-1,3]+stand[3]),prev_sent=float(prior[3]),
                request_yaw=float(a[0]+stand[0]-prior[0]),sent_yaw=float(z['received'][j,step,0]-prior[0]),
                max_error=float(abs(target-z['received'][j,step]).max())))
            requests=np.vstack((requests[1:],a));targets=np.vstack((targets[1:],z['target'][j,step]))
    rescued=[]
    for i,j in [(0,1),(3,2)]:
        old,new=[scores[tag,meta['order'][t]] for t in [i,j]]
        if int(old['stable'])==150 and int(new['stable'])<150:lost.append(tag+'-'+new['arm'])
        rescued.append(bool(int(new['trigger']) and int(new['changed']) and int(old['stable'])<150 and int(new['stable'])==150))
    if snap['eligible']:triggers.append(int(tag))
    if int(tag) in fixed and all(rescued):gains.append(int(tag))
    trials.append(dict(world=int(tag),fixed=int(tag) in fixed,trigger=snap['eligible'],paired_rescue=rescued))
if '--export' in sys.argv:np.savez_compressed(out/'actor.npz',home=home,output=pred,inputs=items)
decision=dict(local=True,applied=triggers,gains=gains,lost=lost,details=trials,eligible_for_full_recheck=len(gains)>=2 and not lost,
              formal_gate_scored=False,learning_updates=0,hardware_io=False)
buf=io.StringIO();wr=csv.DictWriter(buf,list(receipt[0]),lineterminator='\n');wr.writeheader();wr.writerows(receipt)
for name,value in [('decision.json',json.dumps(decision,indent=2)+'\n'),('commands.csv',buf.getvalue())]:
    if '--write' in sys.argv:(out/name).write_text(value,encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==value
print('Verified 32 actor inputs and target vectors; applied',triggers,'fixed paired gains',gains,'lost',lost)
