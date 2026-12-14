"""Read saved simulator states and independently reconstruct the jaw mesh clearance in WSL."""
from pathlib import Path
import json,sys,hashlib,numpy as np,mujoco as mj
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-contact-refresh'
cfg=json.loads((root/'configs/experiments/rise_contact_refresh.json').read_bytes())
src=root/'records/evaluations'/cfg['source']
def check(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    return p
ledger=json.loads(check(src/'collection.json',cfg['collection_sha256']).read_bytes())
plan=json.loads(check(root/'configs/experiments/rise_head_free_streak.json',ledger['protocol_sha256']).read_bytes())
def lookup(data,end):
    if not isinstance(data,dict):return []
    return [v for k,v in data.items() if k.endswith(end) and isinstance(v,str)]+sum((lookup(v,end) for v in data.values() if isinstance(v,dict)),[])
files={}
for name in ('mjlab/envs/manager_based_rl_env.py','mjlab/sim/sim.py','mujoco_warp/_src/forward.py',
             'scripts/validation/getup_live_measured_shift.py','scripts/validation/run_rise_head_free_streak.py',
             'scripts/training/getup_support_credit_device.py','scripts/validation/run_rise_knee_balance.py'):
    p=(root if name.startswith('scripts/') else Path(sys.prefix)/'lib/python3.12/site-packages')/name
    expected=set(lookup(plan,name))
    assert len(expected)==1,(name,expected)
    check(p,next(iter(expected)));files[name]=next(iter(expected))
h=json.loads((root/'configs/experiments/rise_turn_at_428.json').read_bytes())['model_sha256']
file=check(src/'selected-first/pivot-journal/native-planner.mjb',h)
m=mj.MjModel.from_binary_path(str(file));d=mj.MjData(m)
print(m.opt.integrator,m.opt.timestep,m.geom('robot/head_collision').margin)
assert m.opt.integrator in (mj.mjtIntegrator.mjINT_EULER,mj.mjtIntegrator.mjINT_IMPLICITFAST)
gid=m.geom('robot/head_collision').id
assert m.geom_bodyid[gid]==m.body('robot/jaw_soft').id
assert m.geom_type[0]==mj.mjtGeom.mjGEOM_PLANE and m.geom_pos[0,2]==0
mesh=m.mesh(m.geom_dataid[gid]);i=mesh.vertadr[0]
xyz=m.mesh_vert[i:i+mesh.vertnum[0]].astype(float)
def project(q):
    d.qpos[:]=q
    mj.mj_normalizeQuat(m,d.qpos)
    mj.mj_fwdPosition(m,d)
    return np.r_[d.geom_xpos[gid,2],d.geom_xmat[gid,6:]]
with np.load(out.parent/'rise-turn-at-428/turn.npz') as t:tq=t['q'];tv=t['v']
projs=[];inputs=[]
for a,role in enumerate(cfg['roles']):
    b=ledger['branches'][role]
    f=check(src/role/'substeps.npz',b['substeps'])
    with np.load(f) as z:
        ix=[z['ids'].tolist().index(w) for w in cfg['worlds']]
        for key,arr in [('qpos',tq[a]),('qvel',tv[a])]:
            for tag,test in [('post_',arr[:,1:]),('pre_',arr[:,:-1]),('begin_',arr[:,::5])]:
                np.testing.assert_array_equal(z[tag+key][:,ix].transpose(1,0,2),test)
        for name in ('qpos','qvel','ctrl'):
            np.testing.assert_array_equal(z['post_'+name][4:-5:5],z['begin_'+name][1:-1])
        # The newly processed motor control can differ before the next integration.
        inputs.append(np.stack((z['post_ctrl'][4:-5:5][:,ix],z['begin_ctrl'][1:-1][:,ix],z['pre_ctrl'][5::5][:,ix]),axis=2).transpose(1,0,2,3))
    projs.append([[project(q) for q in path] for path in tq[a]])
np.savez_compressed(out/'mesh.npz',projections=projs,controls=inputs,vertices=xyz)
proof=dict(files=files,model=h,integrator=mj.mjtIntegrator(m.opt.integrator).name,mesh_points=len(xyz),
           time_step=m.opt.timestep,worlds=cfg['worlds'],paths=9,controls=[343,429])
(out/'sources.json').write_text(json.dumps(proof,indent=2)+'\n')
print(proof['integrator'],len(xyz),'vertices, verified',len(files),'runtime files')
