"""Displacement balance from 4 ms conditional reconstructions and the archived endpoints."""
from pathlib import Path
import hashlib,io,json,csv,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-forces'
prior=out.parent/'rise-knee-ankle-entry'
meta=json.loads((out/'receipt.json').read_bytes())
assert meta['controls']==379 and meta['physics_steps']==1895
assert not meta['hardware_io'] and not meta['learning_updates']
assert [meta['geoms'][i] for i in ('12','20','30')]==['robot/ankle_left','robot/jaw_soft','robot/ankle_right']
def emit(name,items):
    fp=io.StringIO();wr=csv.DictWriter(fp,list(items[0]),lineterminator='\n');wr.writeheader()
    for r in items:wr.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(fp.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==fp.getvalue(),name
with (prior/'aligned.csv').open() as f:history={(r['role'],int(r['world']),int(r['k'])):r for r in csv.DictReader(f)}
with np.load(prior/'excerpt.npz') as z:old=dict(z)
detail=[];rows=[]
for filename,record in meta['records'].items():
    file=out/filename
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['files'][filename]
    with np.load(file) as z:x=dict(z)
    w=record['world'];branch=record['role'];entry=record['entry']
    a,b=list(old['roles']).index(branch),list(old['worlds']).index(w)
    np.testing.assert_array_equal(x['q'][:,7:],old['q'][a,entry-331:entry-324,b])
    np.testing.assert_array_equal(x['targets'],old['target'][a,entry-332:entry-325,b])
    for t in range(6):
        k=entry+t-1
        rec=history[branch,w,k]
        assert int(rec['from_entry'])==t-1
        info=dict(role=branch,world=w,passed=int(rec['complete']),k=k,relative=t-1)
        v0=x['v'][t].astype(float)
        balance={}
        for n in range(5):
            fetch=lambda f:x[f'{5*t+n}_'+f].astype(float)
            M=fetch('qM');J=fetch('J');force=fetch('force');kind=fetch('type')
            assert np.array_equal(M,M.T) and np.linalg.eigvalsh(M).min()>0
            assert set(kind)<={1,3,6}
            geom=fetch('geom').astype(int);ix=fetch('efc_address').astype(int)
            assert np.all(geom[:,0]==0) and set(geom[:,1])<={12,20,30}
            assert np.array_equal(np.sort(ix.ravel()),np.flatnonzero(kind==6))
            cerr=abs(J.T@force-fetch('qfrc_constraint')).max()
            assert cerr<1e-5
            motors=fetch('qfrc_actuator')
            terms={'free':fetch('qfrc_smooth')-motors,'friction':J[kind==1].T@force[kind==1],
                  'limits':J[kind==3].T@force[kind==3]}
            other=motors.copy()
            for j,name in [(18,'knee_motor'),(19,'ankle_motor')]:
                vec=np.zeros(20);vec[j]=motors[j]
                other-=vec;terms[name]=vec
            terms['other_motors']=other
            for code,name in [(12,'left'),(20,'head'),(30,'right')]:
                pick=ix[geom[:,1]==code].ravel()
                terms[name]=J[pick].T@force[pick]
            dv=.004*np.linalg.solve(M,np.stack(list(terms.values()),axis=1))
            parts={name:dv[:,i] for i,name in enumerate(terms)}
            v=fetch('qvel')
            parts['solver']=.004*fetch('qacc')-dv.sum(axis=1)
            parts['integration']=v-v0-.004*fetch('qacc')
            # In semi-implicit Euler each velocity update persists through the
            # remaining substeps. This identity includes integration differences.
            for key,value in parts.items():
                balance[key]=balance.get(key,0)+.004*(5-n)*value
            d=dict(**info,ms=20*(t-1)+4*(n+1),head_n=terms['head'][2],left_n=terms['left'][2],right_n=terms['right'][2],
                constraint_residual=cerr)
            for j,key in [(18,'knee'),(19,'ankle')]:
                d.update({key+'_v0':v0[j],key+'_v':v[j],key+'_Nm':motors[j],key+'_q':fetch('qpos')[j+1]})
                for p,val in parts.items():d[key+'_'+p]=val[j]
            detail.append(d)
            v0=v
        for j,key in [(18,'knee'),(19,'ankle')]:
            actual=float(x['q'][t+1,j+1])-float(x['q'][t,j+1])
            rebuilt=fetch('qpos')[j+1]-x['q'][t,j+1]
            start=float(x['v'][t,j])
            carry=start*.02
            sums={name:val[j] for name,val in balance.items()}
            err=rebuilt-carry-sum(sums.values())
            assert abs(err)<1e-6
            delta=float(x['targets'][t+1,j-6])-float(x['targets'][t,j-6])
            assert abs(delta-float(rec['right_'+key]))<1e-7 and abs(actual-float(rec['right_'+key+'_actual']))<1e-7
            rows.append(dict(**info,joint=key,command_delta=delta,goal_error=float(x['targets'][t+1,j-6])-float(x['q'][t,j+1]),
                initial_rate=start,actual=actual,rebuilt=rebuilt,position_error=rebuilt-actual,
                end_rate=v0[j],rate_error=v0[j]-x['v'][t+1,j],carry=carry,**sums,roundoff=err))
assert len(rows)==120 and len(detail)==300
entry=[r for r in rows if r['relative']==0]
emit('steps',detail);emit('balance',rows);emit('summary',entry)
print('Verified 300 solver samples, 120 knee/ankle balances and 20 joint entries')
for k in ('position_error','rate_error','roundoff'):
    print(k,'max',max(abs(r[k]) for r in rows),'entry max',max(abs(r[k]) for r in entry))
