"""Pair the earlier 175-prefix with each full restore up to the first possible intervention."""
from pathlib import Path
import hashlib,json,csv,io,sys
import numpy as np

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-knee-batch'
source=root/'records/evaluations/rise-knee-batch'
prior=out.parent/'rise-load-timing'
local=out.parent/'rise-knee-phase'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def verified(f,digest):
    assert sha(f)==digest
    return f
def save(file,data):
    temp=io.StringIO()
    writer=csv.DictWriter(temp,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    if '--write' in sys.argv:file.write_bytes(temp.getvalue().encode())
    assert file.read_bytes()==temp.getvalue().encode()
roles=['selected-first','selected-repeat','phase-a','phase-b']
ids=[297,677,439,465]
target=out/'prefix.npz'
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import window,motor
    node=read(root/'project.json')['goal_execution']['rise_knee_batch']
    meta=read(verified(root/node['collection'],node['collection_sha256']))
    qs=[];cmd=[]
    for role in roles:
        desc=meta['branches'][role]
        a=window(source/role,desc,176,351)
        sent,_=motor(source/role,desc)
        qs.append(a['qpos'][:,ids])
        cmd.append(sent[75:251,ids])
    np.savez_compressed(target,q=np.stack(qs),u=np.stack(cmd),ids=ids,roles=roles)
with np.load(target) as z:
    assert z['roles'].tolist()==roles and z['ids'].tolist()==ids
    Q,U=z['q'].astype(float),z['u'].astype(float)
assert Q.shape==(4,176,4,21) and U.shape==(4,176,4,14)
assert np.isfinite(Q).all() and np.isfinite(U).all()
for i in range(1,4):
    # State 176 already includes five solver steps. Record its measured drift explicitly.
    assert np.isfinite(Q[i,0]).all()
    np.testing.assert_array_equal(U[0,0],U[i,0])
events={(r['role'],int(r['world'])):int(r['eligible']) for r in rows(out/'handoff.csv')}
old=read(prior/'receipt.json')
snap=read(local/'receipt.json')
metrics=[]
def first(d,threshold,start):return int(start+np.flatnonzero(d>threshold)[0]) if np.any(d>threshold) else ''
def tilt(q):return np.degrees(np.arccos(np.clip(1-2*np.square(q[:,4:6]).sum(1),-1,1)))
def compare(q,u,ref,cmd,label,role,w,stop):
    # q[k] is read before u[k] is issued. The last command included is u[stop-1].
    n=stop-175
    joint=np.abs(q[:n,7:]-ref[:n,7:])
    err=joint.max(axis=1)
    delta=np.abs(u[:n]-cmd[:n]).max(axis=1)
    body=np.abs(tilt(q[:n])-tilt(ref[:n]))
    metrics.append(dict(world=w,reference=label,role=role,through_state=stop,through_command=stop-1,
        first_state_exact=int(np.array_equal(q[0],ref[0])),first_joint_gap_rad=float(err[0]),
        first_actual_rad_gt_0p00002=first(err,2e-5,176),first_target_rad_gt_0p00002=first(delta,2e-5,175),
        first_actual_deg_gt_0p1=first(np.degrees(err),.1,176),first_tilt_deg_gt_0p1=first(body,.1,176),
        final_max_joint_deg=round(float(np.degrees(err[-1])),6),final_tilt_gap_deg=round(float(body[-1]),6),
        last_target_gap_rad=round(float(delta[-1]),8)))
for j,w in enumerate(ids):
    stop=snap['snapshots'][str(w)]['clock']
    with np.load(verified(prior/f'{w}.npz',old['traces'][str(w)])) as z:
        q=np.concatenate([z['pre_q'][1:],z['q'][0,:1]]).astype(float)
        u=z['pre_received'].astype(float)
    assert len(q)==len(u)==stop-175
    np.testing.assert_array_equal(q[0],Q[0,0,j])
    np.testing.assert_array_equal(u[0],U[0,0,j])
    for i,role in enumerate(roles):
        end=events.get((role,w),351)
        compare(Q[i,:,j],U[i,:,j],q,u,'local-prefix',role,w,min(end,stop))
        if i:compare(Q[i,:,j],U[i,:,j],Q[0,:,j],U[0,:,j],roles[0],role,w,min(end,events.get((roles[0],w),351),351))
save(out/'divergence.csv',metrics)
print('Verified',len(metrics),'matched prefixes excluding all handoff commands')
