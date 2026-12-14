"""Compare the 20ms scoring decisions to the archived end poses. No extra simulation steps."""
import numpy as np, csv,json,hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/handoff-path-origin'
route=out.parent/'support-delay-route'
raw=root/'records/evaluations/support-delay-route'
cfg=json.loads((root/'configs/experiments/handoff_path_origin.json').read_bytes())
ids=cfg['roll_worlds']
def read(path):return json.loads(path.read_bytes())
def verified(path,h):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h
    return path
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def export():
    info=read(root/'project.json')['goal_execution']['support_delay_route']
    records=read(verified(raw/'collection.json',info['collection_sha256']))
    steps=[];contact=[];mats=[];cache=[]
    import mujoco as mj
    model=mj.MjModel.from_binary_path(str(raw/'selected-first/pivot-journal/native-planner.mjb'))
    data=mj.MjData(model);g=model.geom('robot/head_collision').id
    m=model.geom_dataid[g];vertices=model.mesh_vert[model.mesh_vertadr[m]:model.mesh_vertadr[m]+model.mesh_vertnum[m]]
    for role in cfg['roles'][1:]:
        b=records['branches'][role];folder=raw/role
        verified(folder/'roll-entry-state.pt',cfg['snapshots'][role])
        receipt=read(folder/'entry-file.json')
        assert receipt['sha256']==cfg['snapshots'][role]==b['full_snapshot_sha256'] and receipt['restore']['physical']['counters']==[600,3000]
        trace=[];flags=[]
        for meta in b['chunks']:
            if meta['last']<600 or meta['first']>646:continue
            with np.load(verified(folder/meta['file'],meta['sha256'])) as z:
                keep=(z['control']>=600)&(z['control']<=646)
                trace.extend(z['qpos'][keep][:,ids])
                flags.extend(np.stack([z[key][keep][:,ids] for key in ['ground_contact','head_contact']],axis=2))
        assert len(trace)==47
        with np.load(verified(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:
            fresh=z['fresh'][600:647,ids,:]
            np.testing.assert_array_equal(fresh[:,:,:2],flags)
            cache.append(z['cached'][600:647,ids,:])
        steps.append(trace);contact.append(fresh)
        for seq in trace:
            for x in seq:
                data.qpos[:]=x;mj.mj_normalizeQuat(model,data.qpos);mj.mj_fwdPosition(model,data)
                mats.append(np.r_[data.geom_xpos[g,2],data.geom_xmat[g,6:]])
    np.savez_compressed(out/'endpoints.npz',vertices=vertices,qpos=steps,clock=np.arange(600,647),
            worlds=ids,head=np.array(mats).reshape(2,47,len(ids),4),fresh=contact,cached=cache)
if '--export' in sys.argv:export()
with np.load(out/'endpoints.npz') as z:info=dict(z)
np.testing.assert_array_equal(info['worlds'],ids)
np.testing.assert_array_equal(info['clock'],np.arange(600,647))
angles={(x['role'],int(x['world']),int(x['k'])):x for x in rows(route/'angles.csv')}
mesh=info['vertices']
records=[]
for i,role in enumerate(cfg['roles'][1:]):
    for j,w in enumerate(ids):
        for t,k in enumerate(info['clock']):
            row=angles[role,w,k]
            gr,h,l,r=map(int,info['fresh'][i,t,j])
            assert (gr,h)==(int(row['grounded']),int(row['head']))
            pos=info['head'][i,t,j];gap=1e6*(pos[0]+np.min(mesh@pos[1:]))
            records.append(dict(role=role,world=w,k=k,ground=gr,head=h,left=l,right=r,
                       last_solver_ground=int(info['cached'][i,t,j,0]),head_gap_um=round(gap,4),
                       angle=row['angle'],effective=row['effective'],lost=row['no_contact']))
        sample=[r for r in records if r['world']==w and r['role']==role and r['k']>=624]
        print(role,w,'absent',[int(x['k']) for x in sample if not x['ground']],'k632 gap',round(sample[8]['head_gap_um'],2),'uncounted',round(sum(float(x['lost']) for x in sample),3))
dest=out/'endpoints.csv'
if '--write' in sys.argv:
    with dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(records)
for a,b in zip(rows(dest),records,strict=True):
    for k,v in b.items():
        if k=='head_gap_um':assert abs(float(a[k])-v)<.001
        else:assert a[k]==str(v)
print('Verified',len(records),'sampled contacts and effective roll increments')
