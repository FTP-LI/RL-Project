"""Single negative right roll increment at control step 391, verified from solved contacts."""
from pathlib import Path
import numpy as np,csv,json,sys
from wrench_rise_ground_torque import solve_wrench,rates
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-roll-pulse'
raw=base/'records/evaluations'/out.name
spec=json.loads((base/'configs/experiments/rise_right_roll_pulse.json').read_bytes())
same=np.testing.assert_array_equal
assert spec['roles']==list('ABC') and spec['order']==['first','second']
assert spec['fork']==391 and spec['increment']==.02 and spec['dt']==.004
worlds=spec['fixed'];watch=spec['watch']
assert worlds==[152,176,223,297,404,428,439,677] and watch==[223,297,439,677]
columns=[worlds.index(w) for w in watch]
checks=[];results=[];samples=[];decisions=[]
def get(file):
    f=out/file
    if '--extract' in sys.argv:f.write_bytes((raw/file).read_bytes())
    return f
def save(name,rows):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader();w.writerows(rows)
    with (out/name).open() as f:
        for a,b in zip(csv.DictReader(f),rows,strict=True):
            assert a.keys()==b.keys()
            for k,v in b.items():
                if isinstance(v,float):assert abs(float(a[k])-v)<1e-8
                else:assert a[k]==str(v)

for snap,loc in enumerate(spec['order']):
    receipts=json.loads(get(loc+'-fork.json').read_bytes())
    assert len(receipts)==3 and receipts==[receipts[0]]*3
    receipt=receipts[0]
    assert receipt['proof']['physical']['counters']==[391,1955]
    for key in ['controller','physical_sha256','paths_sha256']:assert len(receipt[key])==64
    trial=[]
    for i,role in enumerate(spec['roles']):
        stem=loc+'-'+role
        data=dict(np.load(get(stem+'.npz')))
        sol=dict(np.load(get(stem+'-ground.npz')))
        for value in [*data.values(),*sol.values()]:assert np.isfinite(value).all()
        same(data['worlds'],worlds);same(sol['worlds'],watch)
        assert data['q'].shape==(33,8,21) and sol['q'].shape==(165,4,21)
        same(data['u'][:-1],data['prev'][1:])
        assert np.max(abs(data['u']-data['prev']))<=.040002
        for name,after in [('q','after'),('v','after_v')]:
            same(sol[name][::5],data[name][:,columns])
            same(sol[name][1:],sol[after][:-1])
        sums,t,j,kind,side,along,torque,M=solve_wrench(sol,watch,3*snap+i,checks)
        if i==0:ref=data
        for name in ['q','v','prev','head','entry']:same(data[name][0],ref[name][0])
        delta=data['u'][0]-ref['u'][0]
        same(np.delete(delta,10,axis=1),0)
        y0,m0=rates(data['q'][0],data['v'][0])
        take=(y0<0)&(data['entry'][0]>=0)&(data['load'][0,:,1:]>=.1).all(1)
        inc=ref['u'][0,:,10]-data['prev'][0,:,10]
        if i==2:np.testing.assert_allclose(delta[:,10],np.where(take,np.maximum(0.,-.02-inc),0),atol=2e-6,rtol=0)
        else:same(delta,0)
        y,mag=rates(data['q'],data['v'])
        good=data['feet'][9:32].all(-1)&(mag[10:]<=1)
        rows=[]
        for col,w in enumerate(worlds):
            ident=dict(snapshot=loc,role=role,world=w)
            row=dict(**ident,change=float(delta[col,10]),issued_change=float(data['u'][0,col,10]-data['prev'][0,col,10]),
               actual_delta_20ms=float(data['q'][1,col,17]-ref['q'][1,col,17]),yaw_391=float(y0[col]),
               yaw_401=float(y[10,col]),total_401=float(mag[10,col]),stable=int(good[:,col].sum()),
               rate=int((mag[10:,col]>1).sum()),feet=int((~data['feet'][9:32,col].all(-1)).sum()),
               right_Nms='',lateral_Nms='',forward_Nms='',net_Nms='',double_count='')
            if w in watch:
                h=watch.index(w)
                sel=(j==h)&(kind==3)&(t<50)
                block=sums[:50,h]
                row.update(right_Nms=float(.004*block[:,3,5].sum()),lateral_Nms=float(.004*side[sel].sum()),
                     forward_Nms=float(.004*along[sel].sum()),net_Nms=float(.004*block[:,:,5].sum()),
                     double_count=int((block[:,2:,2]>=.10*float(sol['weight'])).all(-1).sum()))
                if w in (439,677):
                    a,b=rates(sol['q'][:,h],sol['v'][:,h])
                    for n in range(165):
                        samples.append(dict(**ident,k=391+n//5,ms=4*n,yaw=float(a[n]),total=float(b[n]),
                            angle=float(sol['q'][n,h,17]),actuator=float(sol['actuator'][n,h,10]),
                            right_Nm=float(sums[n,h,3,5]),left_Nm=float(sums[n,h,2,5])))
            results.append(row);rows.append(row)
        trial.append(rows)
    for col,w in enumerate(worlds):
        a,b,c=[rows[col] for rows in trial]
        triggered=int(abs(c['change'])>2.e-5)
        lower=int(c['total_401']<min(a['total_401'],b['total_401']))
        better=int(c['stable']>max(a['stable'],b['stable']))
        less=int(max(a['right_Nms'],b['right_Nms'])<0 and c['right_Nms']>max(a['right_Nms'],b['right_Nms'])) if w in watch else ''
        decisions.append(dict(snapshot=loc,world=w,triggered=triggered,less_negative=less,slower=lower,improved=better,
                         qualifies=int(bool(triggered and lower and less and better)) if w==439 else ''))
save('results.csv',results)
save('signals.csv',samples)
save('decision.csv',decisions)
save('check.csv',checks)
print('6 exact restores, 3960 recorded solver states. Qualifying snapshots for 439:',sum(row['qualifies'] for row in decisions if row['world']==439))
