"""Independent readback of the short fork: rates, commands, support, comparator scatter."""
from pathlib import Path
import numpy as np
import csv,json,sys,hashlib
base=Path(__file__).resolve().parents[2]
stage='rise-right-roll'
out=base/'records/reports'/stage
source=base/'records/evaluations'/stage
mode='--export' in sys.argv
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
if mode:
    info=read(source/'results.json')
    assert info['learning_updates']==0 and info['hardware_io']==False
    roles=list(info['arms'])
    assert len(roles)==3
    ix=info['worlds'].index(677)
    arrays={}
    for role in roles:
        f=source/(role+'.npz')
        assert sha(f)==info['arms'][role]['sha256']
        with np.load(f) as dat:arrays[role]=dict(dat)
    for role in roles:
        z=arrays[role];a=arrays[roles[0]]
        for n in ['q','v','obs','prev','loads','head','feet','proposed','policy','offset']:
            np.testing.assert_array_equal(z[n][0],a[n][0])
        diff=np.argwhere(z['target'][0]!=a['target'][0]).tolist()
        assert diff==([[ix,10]] if role==roles[2] else [])
    np.savez_compressed(out/'states.npz',roles=roles,**{k:np.stack([arrays[name][k][:,ix] if k!='k' else arrays[name][k] for name in roles]) for k in a})
    (out/'receipt.json').write_text(json.dumps(dict(info,states_sha256=sha(out/'states.npz')),indent=2)+'\n')
info=read(out/'receipt.json')
assert sha(out/'states.npz')==info['states_sha256']
with np.load(out/'states.npz') as data:z=dict(data)
roles=z['roles'].tolist()
assert roles==['wait-a','wait-b','limit']
start=info['snapshot']['clock']
assert info['snapshot']['proof']['physical']['counters']==[start,start*5]
assert z['k'].shape==(3,50)
for i in range(3):
    np.testing.assert_array_equal(z['k'][i],np.arange(start,start+50))
    for col in ['q','v','obs','prev','loads','head','feet','proposed','policy','offset']:
        np.testing.assert_array_equal(z[col][i,0],z[col][0,0])
np.testing.assert_allclose(z['received'],z['target'],atol=2e-5,rtol=0)
np.testing.assert_allclose(z['received'][:,:-1],z['prev'][:,1:],atol=2e-5,rtol=0)
assert abs(z['target']-z['prev']).max()<=.040002
diff=np.argwhere(abs(z['target']-z['proposed'])>2e-5)
assert len(diff)>0 and diff[0,1]==0 and np.all(diff[:,0]==2) and np.all(diff[:,2]==10)
for _,j,_ in diff:
    assert 28<=z['offset'][2,j]<=48 and abs(z['limit'][2,j]-z['target'][2,j,10])<=2e-5
for j,t in enumerate(z['offset'][2]):
    raw=z['proposed'][2,j,10]
    value=max(float(raw),float(z['prev'][2,j,10])-.02) if 28<=t<=48 and min(z['loads'][2,j,1:])>=.1 else raw
    assert abs(z['received'][2,j,10]-value)<2e-5
with np.load(out.parent/'rise-slew-fork/states.npz') as prior:
    for f in ['q','v','obs','prev','loads','head','feet','proposed','policy','offset']:
        np.testing.assert_array_equal(z[f][:,0],prior[f][:,0])
assert info['snapshot']==read(out.parent/'rise-slew-fork/receipt.json')['snapshot']
rate=np.linalg.norm(z['v'][:,:,3:6].astype(float),axis=-1)
tilt=np.degrees(np.arccos(np.clip(1-2*np.square(z['q'][:,:,4:6].astype(float)).sum(-1),-1,1)))
rows=[];summary=[]
for i,role in enumerate(roles):
    k=z['k'][i];feet=z['feet'][i];loads=z['loads'][i]
    for j,step in enumerate(k):
        x=z['target'][i,j];a=z['q'][i,j,7:]
        rows.append(dict(role=role,k=int(step),offset=int(z['offset'][i,j]),head_bw=loads[j,0],left_bw=loads[j,1],right_bw=loads[j,2],
            left_contact=int(feet[j,0]),right_contact=int(feet[j,1]),speed=rate[i,j],tilt_deg=tilt[i,j],wz=z['v'][i,j,5],
            observed_wz=z['obs'][i,j,2],right_roll_before=z['proposed'][i,j,10],right_roll_target=x[10],right_roll_measured=a[10],
            yaw_before=z['proposed'][i,j,0],yaw_target=x[0],yaw_measured=a[0],right_yaw_target=x[9],right_yaw_measured=a[9]))
    bad=rate[i]>1
    summary.append(dict(role=role,peak_k=k[rate[i].argmax()],peak=rate[i].max(),over_steps=int(bad.sum()),
         scored_over=int((bad&(k>=401)).sum()),left_gaps=int((~feet[:,0]).sum()),right_gaps=int((~feet[:,1]).sum()),
         min_left=loads[:,1].min(),min_right=loads[:,2].min(),tilt_max=tilt[i].max()))
for file,records in [('motion.csv',rows),('summary.csv',summary)]:
    if mode:
        with (out/file).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');wr.writeheader();wr.writerows(records)
    with (out/file).open() as f:check=list(csv.DictReader(f))
    assert len(check)==len(records)
    for expected,observed in zip(records,check):
        for k,v in expected.items():
            if k=='role':assert v==observed[k]
            else:assert abs(float(observed[k])-v)<1e-6
print('Verified 150 world-677 frames. Changed at',z['k'][2,diff[:,1]].tolist(),'peak rates',rate.max(1).round(5).tolist(),'above 1 from 401',[x['scored_over'] for x in summary])

if not mode:
    # Gate on the fresh solver contact samples, not the coarser control-step flags.
    with np.load(out/'solver.npz') as sol:
        np.testing.assert_array_equal(sol['q'][:,::5],z['q'])
        gaps=(sol['normal'][...,2:4]==0).sum(1)
    peak=rate.max(1)
    scored=np.array([x['scored_over'] for x in summary])
    decision=dict(lower_peak=bool(peak[2]<min(peak[:2])),
                  fewer_over=bool(scored[2]<min(scored[:2])),
                  support_held=bool((gaps[2]<=gaps[:2].min(0)).all()))
    decision.update(advance=all(decision.values()),zero_load=gaps.tolist(),changed=z['k'][2,diff[:,1]].tolist())
    path=out/'decision.json'
    if '--write-decision' in sys.argv:path.write_text(json.dumps(decision,indent=2)+'\n')
    assert read(path)==decision
    print('Short fork decision',decision)
