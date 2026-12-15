"""Read only command-time observations and compare the next three complete control steps."""
from core_rise_replay_momentum import *
from audit_rise_replay_momentum import order
import core_rise_replay_momentum as core
source=out;dest=source.parent/'rise-contact-translation'
home=np.array(read(root/'configs/experiments/rise_knee_feedback.json')['home'],np.float32)[[3,12]]
trials=[];comp=[];scores=[]
for t in tags:
    start,_=early(t);i=349-start
    for mode in ('fixed','motor'):
        z=fixed(t) if mode=='fixed' else load(source/('motor-'+t+'.npz'),read(source/'motor.json')['traces'][t])
        assert (z['ticks'][:,5*i]==349).all()
        s=slice(5*i+5,5*i+20)
        np.testing.assert_array_equal(z['ticks'][:,s],np.tile(np.arange(350,353).repeat(5),(16,1)))
        o=z['obs'][:,i].astype(float);g=o[:,3:6]
        speed=np.linalg.norm(o[:,:3],axis=1)
        tilt=np.degrees(np.arccos(np.clip(-g[:,2]/np.linalg.norm(g,axis=1),-1,1)))
        knee=np.degrees(abs(o[:,[9,18]]+home).mean(1))
        loads=z['load_newton'][:,s,1:4].astype(float)/float(np.asarray(history(t)['weight']).flat[0])
        head=loads[:,:,0]>0
        light=loads[:,:,1:].min(2)<.1
        both=loads[:,:,1:].sum(2)<.65
        good=~(head|light|both)
        a=[]
        for j,label in enumerate(order(t)):
            a.append(dict(tag=t,mode=mode,arm=label,gyro=speed[j],tilt=tilt[j],knee=knee[j],
                head=int(head[j].sum()),one_low=int(light[j].sum()),sum_low=int(both[j].sum()),good=int(good[j].sum())))
        trials+=a
        for kind,ix in [('same',[(0,3),(1,2)]),('different',[(0,1),(3,2)])]:
            rows=[]
            for b in range(4):
                for u,v in ix:
                    x,y=a[4*b+u],a[4*b+v]
                    d={k:y[k]-x[k] for k in ('gyro','tilt','knee','head','one_low','sum_low','good')}
                    r=dict(tag=t,mode=mode,kind=kind,one=x['arm'],two=y['arm'],**d)
                    for k in ('gyro','tilt','knee'):r[k+'_sign']=int(np.sign(d[k]*d['good']))
                    rows.append(r)
            comp+=rows
            result=dict(tag=t,mode=mode,kind=kind,n=len(rows),unequal=sum(r['good']!=0 for r in rows),
                max_gap=max(abs(r['good']) for r in rows),minimum=min(r['good'] for r in a),maximum=max(r['good'] for r in a))
            for k in ('gyro','tilt','knee'):
                for sign,field in [(1,'higher'),(-1,'lower'),(0,'tie')]:
                    result[k+'_'+field]=sum(r['good']!=0 and r[k+'_sign']==sign for r in rows)
            scores.append(result)
assert len(trials)==96 and len(comp)==96
core.out=dest
for k,a in [('observations',trials),('contrasts',comp),('screen',scores)]:emit(k,a)
print('Verified 96 observations, 1440 solver samples and 96 comparisons')
