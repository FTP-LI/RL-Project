"""Reconstruct pre-solve head mesh height and compare it with actual solved loads."""
import csv
import json
from pathlib import Path
import hashlib
import mujoco as mj
import numpy as np
import sys

root=Path(__file__).resolve().parents[2]
stage='roll-nominal-hip'
out=root/'records/reports'/stage
src=root/'records/evaluations'/stage
cfg=json.loads((root/'configs/experiments/roll_nominal_hip.json').read_bytes())
plan=json.loads((root/'configs/experiments/accepted_route_nominal.json').read_bytes())
base=root/plan['record']/cfg['role']
def read(f):
    return json.loads(f.read_bytes())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def table(name,rows):
    with (out/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

ids=cfg['sites']
model_file=base/'pivot-journal/native-planner.mjb'
assert sha(model_file)==cfg['source_hashes'][model_file.relative_to(root).as_posix()]
model=mj.MjModel.from_binary_path(str(model_file))
data=mj.MjData(model)
g=model.geom('robot/head_collision').id
mesh=model.geom_dataid[g]
a=model.mesh_vertadr[mesh]
verts=model.mesh_vert[a:a+model.mesh_vertnum[mesh]]
assert [model.joint('robot/'+n+'_pitch').dofadr.item() for n in ['neck','head']]==[11,12]
assert [model.actuator(k).name for k in [5,6]]==['robot/neck_pitch','robot/head_pitch']
floor=np.flatnonzero(model.geom_type==mj.mjtGeom.mjGEOM_PLANE).item()
assert abs(model.geom_pos[floor,2])<1.e-6
with np.load(base/'trace-0501-0600.npz') as z:
    entered=(z['mode'][-1]==1)&(z['roll_phase'][-1]==1)
traces=[]
clock=[]
summary=[]
groups=[]
roll=[]
evidence={}
initial={}
for arm in cfg['arms']:
    folder=src/arm/cfg['role']/'entry'
    if '--preview' not in sys.argv:
        for f,h in read(folder/'proof.json').items():
            assert sha(folder/f)==h
        receipt=read(folder/'entry-file.json')
        assert receipt['source']==cfg['snapshots'][cfg['source']+'/'+cfg['role']]
        assert receipt['sha256']==sha(folder/'command-entry.pt')
        evidence[arm]={f.name:sha(f) for f in folder.iterdir() if f.is_file() and f.name!='command-entry.pt'}
        with np.load(folder/'boundary.npz') as z,np.load(folder/'landing.npz') as x:
            ready=z['ready']
            assert (z['eligible']<=ready).all() and (ready<=x['landed']).all() and (x['landed']<=entered).all()
            counts={k:int(ready[v].sum()) for k,v in plan['seven_command']['groups'].items()}
            assert counts==receipt['admission']
            roll.append(dict(arm=arm,entered=int(entered.sum()),landed=int(x['landed'].sum()),ready=int(ready.sum()),eligible=int(z['eligible'].sum()),**counts))
    elif not (folder/'window.npz').exists():
        continue
    for f in ['start.npz','restored.npz']:
        with np.load(folder/f) as z:
            for k,v in z.items():
                np.testing.assert_array_equal(v,initial.setdefault((f,k),v))
    with np.load(folder/'support.npz') as z:
        ms,F,counts,q,v,ctrl=(z[k] for k in ['ms','force','counts','qpos','qvel','ctrl'])
        np.testing.assert_array_equal(z['ids'],ids)
    np.testing.assert_array_equal(ms,np.arange(399,941))
    with np.load(folder/'window.npz') as z:
        state={k:z[k] for k in ['k','qpos','qvel','ground_contact','head_contact','actual','weighted','angle']}
    with np.load(folder/'hip.npz') as hip:
        np.testing.assert_array_equal(hip['k'],np.arange(617,621))
        np.testing.assert_array_equal(hip['mask'],np.tile(entered,(4,1)))
        np.testing.assert_allclose(hip['after']-hip['before'],hip['mask']*cfg['offset_rad'],atol=2e-7,rtol=0)
        np.testing.assert_array_equal(hip['after'],state['actual'][17:21,:,11])
    np.testing.assert_array_equal(q[1::20],state['qpos'][19:47,ids])
    np.testing.assert_array_equal(v[1::20],state['qvel'][19:47,ids])
    assert state['k'][0]==601 and state['k'][-1]>=670
    with np.load(folder/'solver.npz') as z:
        np.testing.assert_allclose(F[:,[77,196,775]],z['load'][398:940],rtol=1e-6,atol=1e-7)
    focus=(ms>=401)&(ms<=620)
    for k in range(621,632):
        j=20*(k-600)-399
        assert ms[j]==20*(k-600)
        old=counts[j,:,1]>0
        refreshed=state['head_contact'][k-601]
        new=counts[j+1,:,1]>0
        clock.append(dict(arm=arm,k=k,total=len(old),last_vs_end=int((old!=refreshed).sum()),
            next_vs_end=int((new!=refreshed).sum()),last_yes_end_no=int((old&~refreshed).sum()),
            last_no_end_yes=int((~old&refreshed).sum()),total_end_no=int((~refreshed).sum())))
    head=F[focus,:,1]
    off=(~state['ground_contact'][22:31]).sum(axis=0)
    for w in np.flatnonzero(entered):
        groups.append(dict(arm=arm,world=int(w),weak_ms=int((head[:,w]<=.01).sum()),missed_623_631=int(off[w]),
            head_mean_bw=float(head[:,w].mean()),neck_target_623=float(state['actual'][22,w,5]),
            neck_speed_623=float(state['qvel'][22,w,11]),head_speed_623=float(state['qvel'][22,w,12])))
    for i,w in enumerate(ids):
        vals=[]
        for j in np.flatnonzero(focus):
            # Contact constraints are solved at the start pose. q[j] is post-integration.
            data.qpos[:]=q[j-1,i]
            mj.mj_fwdPosition(model,data)
            zmm=float(1000*((verts@data.geom_xmat[g].reshape(3,3)[2]).min()+data.geom_xpos[g,2]))
            k=600+(int(ms[j])+19)//20
            row=dict(arm=arm,world=w,ms=int(ms[j]),k=k,head_floor_pre_mm=zmm,head_points=int(counts[j,w,1]),next_points=int(counts[j+1,w,1]),next_head_bw=float(F[j+1,w,1]),
                head_bw=float(F[j,w,1]),ground_bw=float(F[j,w,0]),left_bw=float(F[j,w,2]),right_bw=float(F[j,w,3]),
                pitch_speed=float(v[j,i,4]),neck_speed=float(v[j,i,11]),head_speed=float(v[j,i,12]),
                neck_angle=float(q[j,i,12]),head_angle=float(q[j,i,13]),neck_target=float(state['actual'][k-601,w,5]),
                head_target=float(state['actual'][k-601,w,6]),neck_ctrl=float(ctrl[j,i,5]),head_ctrl=float(ctrl[j,i,6]),
                ground_end=int(state['ground_contact'][k-601,w]),head_end=int(state['head_contact'][k-601,w]))
            vals.append(row)
        traces.extend(vals)
        eff=np.minimum(state['angle'][:,w],state['weighted'][:,w])
        summary.append(dict(arm=arm,world=w,weak_ms=sum(r['head_bw']<=.01 for r in vals),
          no_points_ms=sum(r['head_points']==0 for r in vals),peak_gap_mm=max(r['head_floor_pre_mm'] for r in vals),
          missed=' '.join(str(k) for k in range(623,632) if not state['ground_contact'][k-601,w]),
          effective_peak_670=float(eff[:70].max())))
        print(summary[-1])
if '--preview' not in sys.argv:
    table('substeps.csv',traces)
    table('scene.csv',summary)
    table('clock.csv',clock)
    table('population.csv',groups)
    table('admission.csv',roll)
    (out/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(roll)
