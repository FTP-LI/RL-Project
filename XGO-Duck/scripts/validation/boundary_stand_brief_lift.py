"""Offline mode requests only. No communication, no hardware action API."""
from extract_stand_brief_lift import *
from decode_stand_state_packet import decode, audit, WIRE, MASK, INDEX, U32
import csv,io
slots=('walk','getup','roulade')
focus=(316,428,584,677)
faults=('normal','whole','imu','joint')
class SwitchCheck:
    def __init__(self):
        self.locked=False
    def check(self,old,frame,route,ontime):
        errors=audit(frame,.02,old,0.)
        self.locked=self.locked or bool(errors)
        return bool(route and ontime and not self.locked),errors
    def restored(self,hashes,expected,observed,gold):
        if not self.locked or hashes!=expected or not np.isfinite(observed).all() or not np.array_equal(observed,gold):
            raise ValueError('recovery mismatch')
        self.locked=False
def payload(z,w):
    src=np.array([z[k][1,w] for k in ('angles','velocities','previous_target')]).astype(float)
    values=np.zeros((3,15));values[:,list(INDEX)]=np.rad2deg(src)
    def wire(seq,stamp,imu,mask=MASK):
        return WIRE.pack(b'DQS1',1,1,mask,seq,stamp,imu,(seq-1)&U32,*([0]*12),*values.ravel())
    old=wire(U32,(-10000)&U32,(-10000)&U32)
    fresh=wire(0,10000,10000)
    frames=[decode(b) for b in [fresh,old,wire(0,10000,(-10000)&U32),wire(0,10000,10000,MASK^(1<<INDEX[4]))]]
    cur=frames[0]
    np.testing.assert_allclose([cur.angles,cur.velocities,cur.targets],src,rtol=2e-7,atol=1e-8)
    return decode(old),frames
def ontime_flags(z):
    with np.load(checked(out.parent/batch['reference']/'states.npz',batch['ref_sha'])) as f:
        foot=f['feet'][:,52:].transpose(2,0,1,3).reshape(-1,2).all(-1)
    votes=foot[z['neighbors']].all(-1)
    result=(votes[:150]&votes[1:151]&votes[2:152]&z['gate'][:150]).all(0)
    np.testing.assert_array_equal(result,(z['flags'][:150]==15).all(0))
    return result
def evaluate(write=False):
    rows=[];examples=[]
    for role in roles:
        z=load(role);route=z['mode'][1]==3;ontime=ontime_flags(z)
        assert np.all(np.isin(z['mode'][1],[-1,3]))
        totals=np.zeros((4,3),int)
        for w in range(896):
            old,frames=payload(z,w)
            for i,(fault,packet) in enumerate(zip(faults,frames)):
                guard=SwitchCheck()
                yes,problems=guard.check(old,packet,route[w],ontime[w])
                assert yes==bool(route[w] and ontime[w] and not i)
                assert bool(problems)==bool(i)
                if i:assert not guard.check(old,frames[0],True,True)[0]
                totals[i]+=[int(yes),int(bool(problems)),int(guard.locked)]
                if w in focus:
                    examples.append(dict(role=role,world=w,fault=fault,requested=int(route[w]),timely=int(ontime[w]),
                                      trial=int(yes),errors=','.join(problems),locked=int(guard.locked)))
        for fault,(yes,bad,locked) in zip(faults,totals):
            rows.append(dict(role=role,fault=fault,states=896,requested=route.sum(),timely=ontime.sum(),both=(route&ontime).sum(),
                             requested_without_timely=(route&~ontime).sum(),timely_without_request=(ontime&~route).sum(),
                             invalid=bad,locked=locked,trial=yes))
    for name,data in [('boundary',rows),('focus',examples)]:
        buf=io.StringIO();w=csv.DictWriter(buf,data[0],lineterminator='\n');w.writeheader();w.writerows(data)
        path=out/(name+'.csv')
        if write:path.write_bytes(buf.getvalue().encode())
        assert path.read_text(encoding='utf8')==buf.getvalue()
    return examples
def check():
    info=json.loads((out/'rollback.json').read_bytes())
    assert not info['hardware_io'] and info['worlds']==list(focus) and info['roles']==roles
    source=json.loads((out.parent/'offline-slot-rehearsal/packages.json').read_bytes())
    pkgs={v['name']:v for v in source['packages']}
    expected={s:pkgs['factory-policy-slots-d66192d.zip']['entries']['xgoduck_'+s+'.onnx'] for s in slots}
    config=json.loads((root/'configs/experiments/slot_runtime_recovery.json').read_bytes())
    proposed={s:pkgs['pc-low-friction-2247.zip']['entries']['models/'+key+'.onnx'] for s,key in config['slots'].items()}
    assert info['runtime']==source['runtime'] and info['project']==proposed
    with np.load(checked(out/'requests.npz',info['requests'])) as z:
        gold=z['gold'];trial=z['trial']
        valid=[j for j,v in enumerate(x for x in evaluate() if x['fault']=='normal') if v['trial']]
        np.testing.assert_array_equal(z['eligible'],valid)
        assert gold.shape==(3,8,14) and trial.shape==(6,14) and np.isfinite(gold).all() and np.isfinite(trial).all()
        assert np.all(np.max(abs(gold[2,z['eligible']]-trial),axis=1)>0)
        for fault in faults[1:]:
            record=info[fault]
            assert record['restored']==expected and record['rejected'] and record['locked']==8 and record['verified']==8
            np.testing.assert_array_equal(z[fault],gold)
        print('Verified 7168 packet decisions, 24 rollback checks and',gold.size*3,'restored requests')
if __name__=='__main__':
    evaluate('--write' in sys.argv)
    if '--write' not in sys.argv:check()
