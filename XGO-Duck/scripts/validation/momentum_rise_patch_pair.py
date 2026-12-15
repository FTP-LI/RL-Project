"""Audit relative-joint and whole-body contributions to measured world vertical angular speed."""
import numpy as np,hashlib,sys,json,csv,io
from pathlib import Path
root=Path(__file__).resolve().parents[2]
historical='--historical' in sys.argv
stage='rise-early-wrench' if historical else 'rise-patch-pair'
out=root/'records/reports'/stage
cfg=json.loads((root/'configs/experiments'/ (stage.replace('-','_')+'.json')).read_bytes())
meta=json.loads((out/'receipt.json').read_bytes())
states=[]
if historical:
    with (out/'steps.csv').open() as f:signals=list(csv.DictReader(f))
    for file,node in meta['records'].items():
        assert hashlib.sha256((out/file).read_bytes()).hexdigest()==meta['files'][file]
        with np.load(out/file) as z:
            states.append((node['world'],node['role'],node['entry'],z['q'][3:],z['v'][3:]))
else:
    with (out/'impulse.csv').open() as f:signals=list(csv.DictReader(f))
    for tag in cfg['tags']:
        file=out/(tag+'.npz')
        assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['traces'][tag]
        with np.load(file) as z:
            for j,arm in enumerate(meta['order']):
                states.append((int(tag),arm,meta['snapshots'][tag]['clock'],z['q'][j,:11],z['v'][j,:11]))
q=np.concatenate([t[3] for t in states]);v=np.concatenate([t[4] for t in states])
if '--export' in sys.argv:
    import mujoco as mj
    model=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_hash']
    m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
    trunk=m.body('robot/trunk_base').id
    names=[m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)]
    assert m.nv==20 and list(m.jnt_dofadr[1:])==list(range(6,20))
    matrices=[];totals=[]
    for pos,vel in zip(q,v):
        d.qpos[:]=pos;d.qvel[:]=vel
        mj.mj_normalizeQuat(m,d.qpos)
        mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
        a=np.zeros((3,m.nv));mj.mj_angmomMat(m,d,a,trunk)
        matrices.append(a);totals.append(d.subtree_angmom[trunk].copy())
    np.savez_compressed(out/'momentum.npz',A=matrices,H=totals,names=names,model=cfg['model_hash'])
with np.load(out/'momentum.npz') as z:
    A=z['A'];H=z['H'];names=z['names'].tolist();assert str(z['model'])==cfg['model_hash']
assert names[0]=='left_hip_yaw' and names[11]=='right_hip_pitch' and names[5]=='neck_pitch'
v=v.astype(float)
np.testing.assert_allclose(np.einsum('bij,bj->bi',A,v),H,atol=1e-9,rtol=0)
np.testing.assert_allclose(A[:,:,:3],0,atol=1e-9)
quat=q[:,3:7].astype(float);quat/=np.linalg.norm(quat,axis=1)[:,None]
w,x,y,z=quat.T
R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]).transpose(2,0,1)
I=A[:,:,3:6]@R.transpose(0,2,1)
np.testing.assert_allclose(I,I.transpose(0,2,1),atol=1e-9)
assert np.linalg.eigvalsh(I).min()>0
G=np.linalg.inv(I)
whole=np.einsum('ij,ij->i',G[:,2],H)
joint=-(G@A[:,:,6:])[:,2]*v[:,6:]
spin=(R[:,2]*v[:,3:6]).sum(1)
np.testing.assert_allclose(whole+joint.sum(1),spin,rtol=0,atol=1e-8)
vals=np.column_stack((spin,1000*H[:,2],whole,joint[:,:5].sum(1),joint[:,5:9].sum(1),joint[:,9:].sum(1),joint))
fields=['spin','H','whole','left','head','right',*names]
frames=[];window=[]
for (tag,arm,clock,_,_),a in zip(states,vals.reshape(len(states),11,-1)):
    for j,val in enumerate(a):
        frames.append(dict(tag=tag,arm=arm,k=clock+j,ms=j*20,**dict(zip(fields,val))))
    for ms in (20,60,140,200):
        dif=a[ms//20]-a[0]
        if historical:
            # Solve data are reconstructed in individual 20 ms windows.
            with (out/'solves.csv').open() as f:
                impulse=4*sum(float(r['torque']) for r in csv.DictReader(f)
                    if r['role']==arm and int(r['world'])==tag and 0<=int(r['ms'])<ms)
        else:
            impulse=next(float(r['total']) for r in signals if r['arm']==arm and int(r['tag'])==tag and int(r['ms'])==ms)
        window.append(dict(tag=tag,arm=arm,ms=ms,ground=impulse,residual=dif[1]-impulse,**dict(zip(fields,dif))))
for name,table in [('components',frames),('balance',window)]:
    buf=io.StringIO();wr=csv.DictWriter(buf,list(table[0]),lineterminator='\n')
    wr.writeheader()
    for row in table:wr.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
print(stage,'verified',len(frames),'velocity decompositions and',len(window),'impulse checks; max residual',max(abs(r['residual']) for r in window))
