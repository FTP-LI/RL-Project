"""Check matched forks, the actual issued change and the predeclared support test."""
from pathlib import Path
import argparse,csv,io,json
import numpy as np

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-ankle-increment'
raw=root/'records/evaluations'/out.name
cfg=json.loads((root/'configs/experiments/rise_ankle_increment.json').read_text(encoding='utf8'))
parser=argparse.ArgumentParser()
parser.add_argument('--extract',action='store_true')
parser.add_argument('--write',action='store_true')
args=parser.parse_args()
places=['original','xy']
keys=[p+'-'+r for p in places for r in 'ABC']
if args.extract:
    assert args.write
    out.mkdir(parents=True,exist_ok=True)
    rows=[dict(np.load(raw/(key+'.npz'),allow_pickle=False)) for key in keys]
    np.savez_compressed(out/'snapshots.npz',**{k:np.stack([a[k] for a in rows]) for k in rows[0]})
    (out/'restores.json').write_text(json.dumps({p:json.loads((raw/(p+'-fork.json')).read_text()) for p in places},indent=2)+'\n',encoding='utf8')

def report(file,txt):
    if args.write:(out/file).write_text(txt,encoding='utf8',newline='')
    else:assert (out/file).read_text(encoding='utf8')==txt,file

def table(file,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    report(file,buf.getvalue())

proof=json.loads((out/'restores.json').read_text(encoding='utf8'))
data=dict(np.load(out/'snapshots.npz',allow_pickle=False))
worlds=[152,176,223,297,404,428,439,677]
assert cfg['dt']==.004 and cfg['fork']==353 and cfg['increment']==.001 and cfg['roles']==list('ABC')
assert data['worlds'].tolist()==[worlds]*6
assert data['force'].shape==(6,90,8,3) and data['load'].shape==(6,18,8,3)
for value in data.values():assert np.isfinite(value).all()
same=np.testing.assert_array_equal
same(data['pose'][:,::5],data['q'])
same(data['velocity'][:,::5],data['v'])
same(data['after'][:,:-1],data['pose'][:,1:])
same(data['after_v'][:,:-1],data['velocity'][:,1:])
same(data['u'][:,:-1],data['prev'][:,1:])
assert np.max(abs(data['u']-data['prev']))<=.040002
results=[];signals=[];decision={}
for i,place in enumerate(places):
    a=i*3
    b,c=a+1,a+2
    receipts=proof[place]
    assert receipts==[receipts[0]]*3
    assert receipts[0]['proof']['physical']['counters']==[353,1765]
    for label in ['controller','physical_sha256','paths_sha256']:assert len(receipts[0][label])==64
    for name in ['q','v','prev','entry','head']:
        for j in [b,c]:same(data[name][a,0],data[name][j,0])
    u=data['u'][:,0]
    same(u[a],u[b])
    change=u[c]-u[a]
    same(np.delete(change,4,axis=1),0)
    inc=u[a,:,4]-data['prev'][a,0,:,4]
    expected=np.where(data['entry'][a,0]==347,-np.clip(inc,0,.001),0.)
    np.testing.assert_allclose(change[:,4],expected,atol=2e-6,rtol=0)
    support=(data['force'][:,:,:,1:]>=.10).all(-1).sum(1)
    left=data['load'][:,5,:,1]
    win=(left[a]<.1)&(left[b]<.1)&(left[c]>=.1)&(support[c]>np.maximum(support[a],support[b]))
    decision[place]=dict(triggered=[w for j,w in enumerate(worlds) if abs(change[j,4])>2e-5],
                         improved=[w for j,w in enumerate(worlds) if win[j]])
    for j,w in enumerate(worlds):
        for k in [a,b,c]:
            role=keys[k][-1]
            force=data['force'][k,:,j]
            lost=np.flatnonzero(force[:,1]<.10)
            delta=data['after'][k,:,j,11]-data['after'][a,:,j,11]
            results.append(dict(world=w,location=place,role=role,entry=int(data['entry'][k,0,j]),
              target_delta=float(u[k,j,4]-u[a,j,4]),angle_delta_20ms=float(delta[4]),
              angle_delta_100ms=float(delta[24]),left_358=float(left[k,j]),right_358=float(data['load'][k,5,j,2]),
              first_low_ms=int(lost[0]*4) if len(lost) else '',double_count=int(support[k,j]),improved=int(k==c and win[j])))
            if w!=677:continue
            for t in range(90):
                signals.append(dict(location=place,role=role,k=353+t//5,ms=t*4,
                  head=float(force[t,0]),left=float(force[t,1]),right=float(force[t,2]),
                  target=float(data['u'][k,t//5,j,4]),torque=float(data['torque'][k,t,j,4]),
                  next_angle=float(data['after'][k,t,j,11]),next_rate=float(data['after_v'][k,t,j,10])))
table('results.csv',results)
table('signals.csv',signals)
report('decision.json',json.dumps(decision,indent=2)+'\n')
print('Matched forks and 6 x 8 x 90 solves checked',decision)
