"""Compare head contact, loss of support and global rotation after handoff."""
from response_rise_ankle_677_repeats import *

def timeline(tag,z,meta):
    k0=meta['snapshots'][tag]['clock']
    step=np.arange(k0,551)
    phases=[];curves=[]
    def second(mask):
        i=np.flatnonzero(mask[:-1]&mask[1:])
        return int(step[i[0]]) if len(i) else ''
    for h,role in enumerate(meta['order']):
        origin=meta['arms'][tag+'-'+role]
        entry=origin['entry'];fork=origin['fork']
        R=rotation(z['q'][h,:,3:7].astype(float))
        rate=np.einsum('ijk,ik->ij',R,z['v'][h,:,3:6].astype(float))
        tilt=np.degrees(np.arccos(np.clip(R[:,2,2],-1,1)))
        feet=z['feet'][h].astype(bool);load=z['loads'][h]
        near=(step>=entry)&(step<=401)
        start=second(near&(tilt<=5))
        watch=near&(step>=start) if start else near
        loss=second(watch&~feet[:,0])
        phases.append(dict(tag=tag,arm=role,entry=entry,fork=fork,
            upright=start,spin=second(watch&(abs(rate[:,2])>1)),left_low=second(watch&(load[:,1]<.1)),
            left_lost=loss,right_lost=second(watch&~feet[:,1]),outside=second(watch&(tilt>15)),
            head_load=second(watch&(load[:,0]>=.1)),peak_spin=np.max(abs(rate[watch,2]))))
        for j in np.where(near)[0]:
            curves.append(dict(tag=tag,arm=role,k=step[j],age=step[j]-entry,
              tilt=tilt[j],vertical_rate=rate[j,2],left=load[j,1],right=load[j,2],head=load[j,0],
              left_contact=int(feet[j,0]),right_contact=int(feet[j,1])))
    return phases,curves

if __name__=='__main__':
    meta=read(out/'receipt.json');points=[];data=[]
    for tag in meta['snapshots']:
        p,c=timeline(tag,load(tag,meta),meta)
        points.extend(p);data.extend(c)
    emit('timing.csv',points);emit('rise.csv',data)
    print('Verified',len(points),'handoff sequences and',len(data),'measured states through step 401')
