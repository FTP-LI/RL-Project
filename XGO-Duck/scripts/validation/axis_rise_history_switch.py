"""Identify the actual right hip feedback axis from recorded gyro, gravity and lag."""
from pathlib import Path
import sys,numpy as np,hashlib,json,csv,io
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-history-switch'
src=base/'records/evaluations/rise-wait-floor'
with np.load(out/'inputs.npz') as z:data=dict(z)
roles=['selected-first','selected-repeat','support-a','support-b','floor-a','floor-b']
loads={(x['role'],int(x['world']),int(x['k'])):x for x in csv.DictReader((out.parent/'rise-wait-floor/loads.csv').open())}
if '--export' in sys.argv:
    cfg=json.loads((base/'configs/experiments/rise_history_switch.json').read_bytes())
    file=src/'collection.json'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==cfg['sources'][file.relative_to(base).as_posix()]
    meta=json.loads(file.read_bytes())
    ref=np.empty((48,33,7))
    damping=np.zeros((48,31))
    for m,role in enumerate(roles):
        br=meta['branches'][role]
        receipt=br['chunks'][2];f=src/role/receipt['file']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt['sha256']
        e=src/role/'pivot-journal/dwell-events.json'
        assert hashlib.sha256(e.read_bytes()).hexdigest()==br['dwell-events.json']
        events=json.loads(e.read_bytes())
        with np.load(f) as z:
            q=z['quaternion'];omega=z['angular_velocity']
            np.testing.assert_array_equal(z['control'],np.arange(301,401))
        for i,(a,w,k) in enumerate(data['ids']):
            if a!=m:continue
            t=slice(k-303,k-301+31)
            ref[i]=np.column_stack((q[t,w],omega[t,w]))
            for event in events[str(w)]:
                n=event['control']-k
                if 0<=n<31:damping[i,n]=event['hip_rad']
    np.savez_compressed(out/'axis.npz',ref=ref,damping=damping)
with np.load(out/'axis.npz') as z:ref,damping=z['ref'],z['damping']
rows=[]
for i,(a,w,k) in enumerate(data['ids']):
    qw,x,y,u=ref[i,:,:4].T
    up=np.stack([2*(x*u-qw*y),2*(y*u+qw*x),1-2*(x*x+y*y)],-1)
    omega=ref[i,:,4:]
    for n in range(31):
        r=loads[roles[a],w,k+n]
        gyro=data['inputs'][i,n,:3].astype(float)
        grav=data['inputs'][i,n,3:6].astype(float)
        projected=-grav/np.linalg.norm(grav)
        transverse=np.array([0,-grav[2],grav[1]])/np.linalg.norm(grav[1:])
        assert abs(projected@transverse)<1e-8
        t=n+2;g=t-int(r['gyro_lag']);p=t-int(r['gravity_lag'])
        assert 0<=g<=t and 0<=p<=t
        spin=omega[t]@up[t];lagged=omega[g]@up[g]
        yaw=gyro@projected;rate=gyro@transverse
        rows.append(dict(role=roles[a],world=w,n=n,k=k+n,gyro_lag=t-g,gravity_lag=t-p,
            gyro_error=np.linalg.norm(gyro-omega[g]),up_error=np.linalg.norm(projected-up[p]),
            ref_spin=spin,lag_spin=lagged,measured_spin=yaw,feedback=rate,
            applied=float(damping[i,n]),left_bw=r['left_bw'],right_bw=r['right_bw'],head=r['head_contact']))
        error=''
        if n>=24:
            prior=data['prev'][i,n,11]
            lo,hi=data['limits'][11]
            initial=prior+np.clip(np.clip(data['stand'][11]+data['history'][i,n,11],lo,hi)-prior,-.04,.04)
            updated=initial
            if int(r['head_contact'])==0 and min(float(r['left_bw']),float(r['right_bw']))>=.1:
                dest=np.clip(initial-np.sign(rate)*min(.04,.02*max(abs(rate)-.30,0.)),lo,hi)
                updated=prior+np.clip(dest-prior,-.04,.04)
            error=max(abs(updated-data['sent'][i,n,11]),abs(updated-initial-damping[i,n]))
            assert error<=2e-5,(roles[a],w,k+n,error)
        rows[-1]['cmd_error']=error
assert len(rows)==1488 and sum(v['cmd_error']!='' for v in rows)==336
summary=[]
for i,(a,w,k) in enumerate(data['ids']):
    vs=rows[31*i:31*(i+1)]
    for t in range(1,31):
        assert vs[t]['k']==vs[t-1]['k']+1
    def onset(field):
        return next((n for n in range(29) if all(abs(v[field])>1 for v in vs[n:n+3])),None)
    summary.append(dict(role=roles[a],world=w,entry=k,spin3=onset('ref_spin'),pitch3=onset('feedback'),
        peak_spin=max(abs(v['ref_spin']) for v in vs),peak_pitch=max(abs(v['feedback']) for v in vs),
        **{f'spin_{n}':vs[n]['ref_spin'] for n in [0,6,12,18,24,27,30]}))
for name,table in [('axis',rows),('rotation',summary)]:
    buf=io.StringIO();wr=csv.DictWriter(buf,list(table[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(table)
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
print('Verified 1488 rotation pairs and 336 pitch corrections. Spin absolute error, current and lag-matched:',
    *[round(float(np.mean([abs(r[key]-r['measured_spin']) for r in rows])),6) for key in ('ref_spin','lag_spin')])
