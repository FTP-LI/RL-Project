"""Offline wire tests on simulated joint readings. No transport, clocks or live loops."""
from recount_stand_route_freshness import spec,out,emit,np
from decode_stand_state_packet import INDEX,MASK,U32,WIRE,decode,audit

def packet(t,values,imu=None,mask=MASK):
    # Cross uint32 clock and packet wrap. IMU contents are placeholders.
    stamp=lambda n: (n*20000-10000)&U32
    return WIRE.pack(b'DQS1',1,1,mask,(t-1)&U32,stamp(t),stamp(t if imu is None else imu),
                     (t-2)&U32,*([0]*12),*values)
def run():
    rows=[]
    for role in spec['roles']:
        with np.load(out/(role+'.npz')) as z:
            src=np.stack([z[k] for k in ('angles','velocities','previous_target')],axis=2)
            assert src.shape==(4,896,3,14) and np.isfinite(src).all()
            packed=np.zeros((4,896,3,15))
            packed[:,:,:,INDEX]=np.rad2deg(src.astype(float))
            for b,k in enumerate(spec['checks']):
                data=[dict(role=role,step=k,mode_nonnegative=int((z['mode'][b]>=0).sum()),bridge=int(np.count_nonzero(z['bridge'][b])),
                           source=key,length=n,detected=0,first_full_after_gap=2 if key=='whole' else 1)
                      for key in ['imu','joint','whole'] for n in (1,2,3)]
                restored=[]
                for values in packed[b].reshape(896,45):
                    raw=values.tolist()
                    full=[decode(packet(t,raw)) for t in range(6)]
                    restored.append((full[0].angles,full[0].velocities,full[0].targets))
                    assert all(not audit(full[t],t*.02,full[t-1],(t-1)*.02) for t in range(1,6))
                    streams=dict(whole=[full[0]]*4,imu=[decode(packet(t,raw,imu=0)) for t in range(4)],
                                 joint=[decode(packet(t,raw,mask=MASK^(1<<INDEX[4]))) for t in range(4)])
                    for row in data:
                        source=row['source'];n=row['length'];prev=full[0]
                        reason={'whole':'sequence','imu':'imu_us','joint':'servo_missing'}[source]
                        for t in range(1,n+1):
                            current=streams[source][t]
                            assert reason in audit(current,t*.02,prev,(t-1)*.02)
                            prev=current
                        for t in range(n+1,n+3):
                            problems=audit(full[t],t*.02,prev,(t-1)*.02)
                            if not problems:break
                            assert problems==('sequence',)
                            prev=full[t]
                        assert t-n==row['first_full_after_gap'] and not problems
                        row['detected']+=1
                np.testing.assert_allclose(restored,src[b],rtol=2.e-7,atol=1e-8)
                rows+=data
    emit('packets',rows)
    print('Offline records',sum(r['detected'] for r in rows),'burst sets. Clock wrap and 14-joint mapping verified.')
if __name__=='__main__':run()
