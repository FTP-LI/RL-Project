"""Recheck the support timeline using published trajectories and jaw mesh projections."""
from pathlib import Path
import numpy as np,hashlib,csv,json,sys
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-contact-refresh'
cfg=json.loads((root/'configs/experiments/rise_contact_refresh.json').read_bytes())
for path,sha in cfg['sources'].items():
    f=root/path
    assert hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n') if f.suffix=='.csv' else f.read_bytes()).hexdigest()==sha,path
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
with np.load(out/'mesh.npz') as z:
    projection=z['projections'];ctrl=z['controls'];pts=z['vertices']
meta=json.loads((out/'sources.json').read_bytes())
assert meta['integrator']=='mjINT_IMPLICITFAST' and meta['time_step']==.004
assert len(pts)==meta['mesh_points'] and projection.shape==(3,3,441,4)
np.testing.assert_array_equal(ctrl[:,:,:,0],ctrl[:,:,:,1])
unit=projection[...,1:]
np.testing.assert_allclose(np.linalg.norm(unit,axis=-1),1,atol=1.e-10)
# Plane is z=0. Compute the lowest point in micrometres, keeping mesh data in double precision.
gap=(projection[...,0]+np.array([(pts@v).min() for v in unit.reshape(-1,3)]).reshape(unit.shape[:-1]))*1e6
with np.load(out.parent/'rise-turn-at-428/turn.npz') as z:
    bw=z['bw'][...,1].astype(float)
    q=z['q'];vel=z['v'];u=z['u']
src=out.parent/cfg['source']
with np.load(src/'handoff-traces.npz') as z:
    ix=[z['worlds'].tolist().index(w) for w in cfg['worlds']]
    assert z['roles'].tolist()==cfg['roles']
    for name,raw in [('q',q),('v',vel)]:np.testing.assert_array_equal(raw[:,:,::5],z[name][:,:,ix].transpose(0,2,1,3))
    loads=z['bw'][:,:,ix,0].transpose(0,2,1)
with np.load(src/'intervals.npz') as z:
    np.testing.assert_array_equal(bw,z['bw'][:,:,ix,0].transpose(0,2,1))
events={(r['role'],int(r['world']),int(r['k'])):r for r in read(src/'gate.csv')}
old=read(out.parent/'rise-turn-at-428/readings.csv')
timeline=[];counts=[]
for a,role in enumerate(cfg['roles']):
    for j,w in enumerate(cfg['worlds']):
        for k in range(cfg['start'],cfg['end']+1):
            t=(k-342)*5
            row=events[role,w,k]
            prev,now,nxt=bw[a,j,t-1],float(loads[a,j,k-342]),bw[a,j,t]
            assert abs(float(row['head'])-now)<1e-6
            flag=int(row['contact'])
            delta=np.max(abs(ctrl[a,j,k-343,2]-ctrl[a,j,k-343,1]))
            before,current,after=gap[a,j,t-1:t+2]
            timeline.append(dict(role=role,world=w,k=k,pre_um=before,at_um=current,post_um=after,
                prev_bw=prev,decision_bw=now,next_bw=nxt,flag=flag,clock=int(row['clock']),
                motor_change=float(delta),right_knee=float(u[a,j,t,12]),changed=int((prev>0)!=(now>0)),
                flag_gap=int(flag!=(now>0)),next_gap=int((nxt>0)!=(now>0)),
                pre_mesh_gap=int((before<0)!=(prev>0)),at_mesh_gap=int((current<0)!=(now>0))))
        subset=timeline[-87:]
        counts.append(dict(role=role,world=w,N=len(subset),**{key:sum(r[key] for r in subset)
            for key in ['changed','flag_gap','next_gap','pre_mesh_gap','at_mesh_gap']}))
assert len(old)==len(timeline)==783
for x,y in zip(old,timeline):
    assert (x['role'],int(x['world']),int(x['k']))==(y['role'],y['world'],y['k'])
    assert float(x['solved_head'])==y['prev_bw'] and abs(float(x['decision_head'])-y['decision_bw'])<1e-7
    assert int(x['flag'])==y['flag'] and int(x['different'])==y['changed']
def save(file,rows):
    f=out/file
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    prev=read(f)
    assert len(prev)==len(rows)
    for a,b in zip(prev,rows):
        for key,x in b.items():
            if isinstance(x,str):assert a[key]==x
            else:assert abs(float(a[key])-x)<1.e-7
save('timeline.csv',timeline)
save('counts.csv',counts)
focus=[r for r in timeline if [r['world'],r['k']] in cfg['focus']]
assert len(focus)==9
save('focus.csv',focus)
for key in ('changed','flag_gap','next_gap','pre_mesh_gap','at_mesh_gap'):
    print(key,sum(r[key] for r in timeline))
print('Checked',len(timeline),'triples and',len(focus),'event readings on',len(pts),'mesh vertices')
