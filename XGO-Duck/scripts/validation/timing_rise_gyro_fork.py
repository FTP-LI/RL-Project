"""Crossover: apply both rules to each of the same two measured IMU histories."""
from recount_rise_gyro_fork import correct,selective,meta,data,np,emit,roles,tilt,speed
h=meta['worlds'].index(677)
rows=[]
for k in range(353,383):
    n=k-349
    for j in [2,3]:
        seq=data['obs'][j,n-2:n+1,h]
        ages=data['ages'][j,n-2:n+1,h]
        a,r=correct(seq,ages)
        b,s=selective(seq,ages)
        x=seq[-1]
        omega=seq[-1,:3]-seq[-2,:3]
        d=np.diff(seq[:,:3].astype(float),axis=0)
        margin=np.where(d[0]*d[1]>0,np.min(abs(d),axis=0),0)-.12
        y=x.copy();y[:3]+=omega
        dr=-.01*(y[:3].astype(float)+x[:3])
        u=np.linalg.norm(dr);z=np.cross(dr,x[3:6])
        y[3:6]+=np.sinc(u/np.pi)*z+.5*np.sinc(u/(2*np.pi))**2*np.cross(dr,z)
        def rate(v):
            return float(np.degrees(np.cross(v[3:6],v[:3])[2]/np.linalg.norm(v[3:5])))
        full=rate(y);y[:3]=x[:3]+.5*omega
        if k<382:
            assert tuple(ages[-1])==(1,1) and r==s
            np.testing.assert_array_equal(a,b)
            assert r==bool(max(margin)>0 and full*rate(x)>0 and rate(y)*rate(x)>0)
        else:assert tuple(ages[-1])==(1,0)
        assert np.array_equal(data['sensed'][j,n,h],a if j==2 else b)
        rows.append(dict(k=k,role=roles[j],gyro_age=int(ages[-1,0]),gravity_age=int(ages[-1,1]),
            old_gate=int(r),expanded_gate=int(s),applied=int(data['used'][j,n,h]),
            margin=float(max(margin)),axis='xyz'[int(np.argmax(margin))],observed=rate(x),
            full=full if k<382 else '',half=rate(y) if k<382 else '',
            tilt=float(tilt[j,n,h]),speed=float(speed[j,n,h]),
            **{key+'_max':float(max(abs(data[key][2,n,h]-data[key][3,n,h]))) for key in ['q','obs','policy','received']}))
emit('timing.csv',rows)
for key in ['received_max','applied','gravity_age']:
    for a,b in zip(rows[::2],rows[1::2]):
        if (a[key]>2e-5 if key=='received_max' else a[key]!=b[key] if key=='applied' else a[key]==0):
            print(key,a['k']);break
print('Verified 60 paired histories')
