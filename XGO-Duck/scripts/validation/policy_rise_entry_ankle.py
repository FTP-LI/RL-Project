"""Fixed-input analysis of one-step changes in the standing actor, never a rollout."""
from pathlib import Path
import csv,math,hashlib,json,io,sys
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-entry-ankle'
meta=json.loads((out/'receipt.json').read_bytes())
groups=['gyro','gravity','position','velocity','history']
slices=[(0,3),(3,6),(6,20),(20,34),(34,48)]
if '--export' in sys.argv:
    import torch
    from getup_value_bootstrap import td
    from evaluate_getup_dual_pose_route import guarded_actor
    torch.set_num_threads(1)
    spec=json.loads((root/'configs/experiments/rise_entry_ankle.json').read_bytes())
    plan=json.loads((root/spec['source_plan']).read_bytes())
    model=plan['models']['stand-and-base']
    assert hashlib.sha256((root/model['model']).read_bytes()).hexdigest()==model['model_sha256']
    actor=guarded_actor(model,'cpu')
    home=np.array(plan['environment']['model_home'],np.float32)
    stand=np.array(plan['policy_home']['stand-and-base'],np.float32)
    mixes=[];swaps=[]
    with torch.inference_mode():
        for tag in ('297','677'):
            assert meta['snapshots'][tag]['clock']==352
            with np.load(out/(tag+'.npz')) as z:
                for j in range(4):
                    inputs=[]
                    for n in range(19,40):
                        state=z['obs'][j,n].copy()
                        state[6:20]+=home-stand
                        state[34:48]=z['policy'][j,n-1]
                        if n>=27:
                            gap=np.abs(stand[None,:]+z['policy'][j,n-3:n]-z['target'][j,n-3:n])
                            if (np.diff(gap[:,[3,12]],axis=0)>.04).all(axis=0).any():
                                state[34+np.array([3,12])]=z['prev'][j,n,[3,12]]-stand[[3,12]]
                        state[48:]=0
                        pred=actor(td('actor',torch.from_numpy(state[None])))[0].numpy()
                        np.testing.assert_allclose(pred,z['policy'][j,n],atol=2e-5,rtol=0)
                        inputs.append(state)
                    for step,(x,y) in enumerate(zip(inputs,inputs[1:]),20):
                        # Keep current sensor values fixed and replace just one history component.
                        test=np.repeat(y[None],29,axis=0)
                        for i in range(14):
                            test[1+i,34+i]=x[34+i]
                            test[15+i,34+i]=z['prev'][j,step,i]-stand[i]
                        swaps.append(actor(td('actor',torch.from_numpy(test)))[:,0].numpy())
                        data=np.repeat(x[None],32,axis=0)
                        for k,(a,b) in enumerate(slices):data[((np.arange(32)>>k)&1)>0,a:b]=y[a:b]
                        mixes.append(actor(td('actor',torch.from_numpy(data)))[:,0].numpy())
    np.savez_compressed(out/'mixtures.npz',swaps=np.stack(swaps).reshape(2,4,20,29),raw=np.stack(mixes).reshape(2,4,20,32),model=model['model_sha256'])
rows=[]
with np.load(out/'mixtures.npz') as z:raw=z['raw'].astype(float)
assert raw.shape==(2,4,20,32)
for t,tag in enumerate(('297','677')):
    with np.load(out/(tag+'.npz')) as z:
        for j,arm in enumerate(meta['order']):
            for n in range(20,40):
                y=raw[t,j,n-20]
                np.testing.assert_allclose(y[[0,-1]],z['policy'][j,n-1:n+1,0],atol=2e-5,rtol=0)
                effects={}
                for i,name in enumerate(groups):
                    effects[name]=sum((y[m|(1<<i)]-y[m])/(5*math.comb(4,m.bit_count())) for m in range(32) if not (m>>i)&1)
                assert abs(sum(effects.values())-(y[-1]-y[0]))<1e-8
                rows.append(dict(tag=tag,arm=arm,k=352+n,raw_delta=y[-1]-y[0],sent_delta=float(z['received'][j,n,0]-z['prev'][j,n,0]),
                    dominant=max(effects,key=lambda k:abs(effects[k])),**effects))
buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
wr.writeheader();wr.writerows(rows)
dst=out/'policy.csv'
if '--write' in sys.argv:dst.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert dst.read_text(encoding='utf8')==buf.getvalue()
print('Verified 160 adjacent policy comparisons, 5120 mixtures and 5 inputs')

with np.load(out/'mixtures.npz') as z:checks=z['swaps'].astype(float)
assert checks.shape==(2,4,20,29) and np.isfinite(checks).all()
np.testing.assert_allclose(checks[:,:,:,0],raw[:,:,:,-1],atol=2e-5,rtol=0)
records=[]
for row,vals in zip(rows,checks.reshape(-1,29),strict=True):
    lag=vals[0]-vals[1:15]
    sent=vals[15:]-vals[0]
    i=int(np.argmax(abs(lag)))
    records.append(dict(tag=row['tag'],arm=row['arm'],k=row['k'],largest=meta['names'][i],
                   lag_effect=lag[i],replace_sent=sent[i],left_yaw_sent=sent[0],
                   **{'lag_'+name:v for name,v in zip(meta['names'],lag)},
                   **{'sent_'+name:v for name,v in zip(meta['names'],sent)}))
buf=io.StringIO();wr=csv.DictWriter(buf,list(records[0]),lineterminator='\n')
wr.writeheader();wr.writerows(records)
dst=out/'history.csv'
if '--write' in sys.argv:dst.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert dst.read_text(encoding='utf8')==buf.getvalue()
print('Verified 160 fixed states with 14 lag and 14 sent-action substitutions each')

# The full plan stays local. Export only the two standing offsets used by this replay.
ref=out/'knees.json'
if '--export' in sys.argv:
    ref.write_text(json.dumps([float(stand[i]) for i in (3,12)])+'\n',encoding='utf8',newline='\n')
offset=np.array(json.loads(ref.read_bytes()),np.float32)
assert meta['names'][3]=='left_knee' and meta['names'][12]=='right_knee'
switch=[]
for tag in ('297','677'):
    with np.load(out/(tag+'.npz')) as z:
        for j,arm in enumerate(meta['order']):
            ask=z['policy'][j][:,[3,12]]+offset
            sent=z['target'][j][:,[3,12]]
            gap=abs(ask-sent)
            for n in range(25,40):
                use=n>=27 and (np.diff(gap[n-3:n],axis=0)>.04).all(axis=0).any()
                switch.append(dict(tag=tag,arm=arm,k=n+352,source='sent' if use else 'policy',
                    previous_left=float(ask[n-1,0]),sent_left=float(sent[n-1,0]),gap_left=float(gap[n-1,0]),
                    gap_right=float(gap[n-1,1]),input_left=float((sent if use else ask)[n-1,0]-offset[0])))
buf=io.StringIO();wr=csv.DictWriter(buf,list(switch[0]),lineterminator='\n')
wr.writeheader();wr.writerows(switch)
dst=out/'switch.csv'
if '--write' in sys.argv:dst.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert dst.read_text(encoding='utf8')==buf.getvalue()
print('Verified 120 knee history decisions along with 160 adjacent policy comparisons and 4480 substitutions')
