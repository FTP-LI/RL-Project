"""Kinematic reconstruction from saved states. No dynamics or contact-force replay."""
from pathlib import Path
import numpy as np,hashlib,json,csv,sys
base=Path(__file__).resolve().parents[2];out=base/'records/reports/rise-count-onset'
with np.load(out/'onset.npz') as z:a=dict(z)
f=out/'sole.npz'
if '--geometry' in sys.argv:
    import mujoco as mj
    file=base/'records/evaluations/stand-velocity-counts/selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/stand_head_clearance.json').read_bytes())['model']
    model=mj.MjModel.from_binary_path(str(file));d=mj.MjData(model)
    g=model.geom('robot/left_foot_collision').id
    mesh=model.geom_dataid[g];body=model.geom_bodyid[g];idx=model.mesh_vertadr[mesh]
    assert mesh>=0
    v=model.mesh_vert[idx:idx+model.mesh_vertnum[mesh]].astype(float)
    mats=[];origins=[]
    for i in range(3):
        for m in range(0,281,4):
            d.qpos[:]=a['post_qpos'][i,34+m//4,0];d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
            mj.mj_fwdPosition(model,d)
            R=d.xmat[body].reshape(3,3)
            if i==0 and m==0:
                foot=(v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.xpos[body])@R
            assert np.allclose(foot@R.T+d.xpos[body],v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g],rtol=0,atol=1e-9)
            mats.append(R[2].copy());origins.append(d.xpos[body,2])
    np.savez_compressed(f,sole=foot,vertical=mats,height=origins)
with np.load(f) as z:
    foot=z['sole'];up=z['vertical'];height=z['height']
assert up.shape==(213,3)
np.testing.assert_allclose(np.linalg.norm(up,axis=1),1,atol=1e-8)
mid=(foot.max(0)+foot.min(0))/2
z=(up@foot.T+height[:,None])*1000
def dec(x):return round(float(x),6)
records=[]
for i,role in enumerate(a['roles']):
    for j in range(71):
        t=i*71+j;low=z[t].argmin();x,y,_=(foot[low]-mid)*1000
        d=dict(role=role,ms=j*4,lowest_mm=dec(z[t,low]),x_mm=dec(x),y_mm=dec(y),center_mm=dec((height[t]+up[t]@mid)*1000))
        for ax,name in enumerate('xy'):
            for side,sign in [('plus',1),('minus',-1)]:
                mask=sign*(foot[:,ax]-mid[ax])>=np.ptp(foot[:,ax])*.25
                d[name+'_'+side]=dec(z[t,mask].min())
        d['load_next']=dec(a['post_bw'][i,35+j,0,2]);records.append(d)
if '--write' in sys.argv:
    with (out/'sole.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');wr.writeheader();wr.writerows(records)
with (out/'sole.csv').open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in records]
print('Verified',len(records),'left sole states,',len(foot),'vertices, extent (mm)',np.round(np.ptp(foot,axis=0)*1000,2))
# Resolve the height difference at both ends of the foot under all joint replacement orders.
import itertools
dest=out/'alternatives.npz'
groups=[[2],list(range(3,7)),list(range(7,10)),[10],[11]]
assert a['names'].tolist()[:5]==['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle']
if '--geometry' in sys.argv:
    d=mj.MjData(model)
    mats=[];origins=[]
    for ms in (160,164,168,172,176,180):
        series=a['post_qpos'][:,34+ms//4,0]
        for i in range(2):
            for mask in range(32):
                q=series[i].astype(float)
                for ix,group in enumerate(groups):
                    if mask&(1<<ix):q[group]=series[2,group]
                d.qpos[:]=q;d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
                mj.mj_fwdPosition(model,d)
                origins.append(d.xpos[body,2]);mats.append(d.xmat[body].reshape(3,3)[2].copy())
    np.savez_compressed(dest,height=origins,vertical=mats)
with np.load(dest) as z:
    alt=(z['vertical']@foot.T+z['height'][:,None])*1000
assert alt.shape==(384,len(foot))
parts=[]
for key,sign in [('y_plus',1),('y_minus',-1)]:
    selected=sign*(foot[:,1]-mid[1])>=np.ptp(foot[:,1])*.25
    h=alt[:,selected].min(1).reshape(6,2,32)
    for t,ms in enumerate((160,164,168,172,176,180)):
        for i in range(2):
            y=h[t,i]
            assert abs(y[0]-records[71*i+ms//4][key])<1e-6 and abs(y[-1]-records[142+ms//4][key])<1e-6
            # Marginal change averaged over the 120 orders. Feet are recomputed at each pose.
            terms=np.zeros(5)
            for order in itertools.permutations(range(5)):
                mask=0
                for ix in order:
                    prev=mask;mask|=1<<ix
                    terms[ix]+=(y[mask]-y[prev])/120.
            assert abs(sum(terms)-y[-1]+y[0])<1e-10
            parts.append(dict(side=key,ms=ms,reference=a['roles'][i],gap_mm=dec(y[-1]-y[0]),
                **dict(zip(('trunk_z','rotation','hip','knee','ankle'),map(dec,terms)))))
if '--write' in sys.argv:
    with (out/'contributions.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(parts[0]),lineterminator='\n');wr.writeheader();wr.writerows(parts)
with (out/'contributions.csv').open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in parts]
print('Verified',len(parts),'geometry comparisons using 120 replacement orders each')
