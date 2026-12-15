"""Offline packet reader and causal re-confirmation. No actuator or mode outputs."""
from extract_stand_brief_lift import *
from decode_stand_state_packet import decode,audit,MASK,INDEX
from packets_stand_route_freshness import packet
import csv,io
def emit(name,seq):
    b=io.StringIO();writer=csv.DictWriter(b,list(seq[0]),lineterminator='\n');writer.writeheader()
    writer.writerows(seq)
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_bytes(b.getvalue().encode())
    assert f.read_text(encoding='utf8')==b.getvalue()
class History:
    """Track votes only when the corresponding inputs are valid and in order."""
    def __init__(self,n):
        self.last=None;self.host=None
        self.votes=np.zeros(n,dtype=int);self.good=np.zeros(n,dtype=int)
    def add(self,frame,seconds,legs,imu):
        errors=audit(frame,seconds,self.last,self.host)
        self.last,self.host=frame,seconds
        if set(errors)-{'imu_us','imu_invalid'}:
            self.votes.fill(0)
        else:self.votes=np.where(legs,self.votes+1,0)
        if errors:self.good.fill(0)
        else:self.good=np.where(imu&(self.votes>=3),self.good+1,0)
        return errors,self.good>=150
def make(t,src,n,values):
    mask=MASK;clock=t
    if 1<=t<=n:
        if src=='whole':t=clock=0
        elif src=='imu':clock=0
        else:mask=MASK^(1<<INDEX[4])
    return decode(packet(t,values,imu=clock,mask=mask))
def lag(src,n,vals):
    state=History(1);yes=np.ones(1,bool);trace=[]
    for t in range(-2,n+6):
        reasons,_=state.add(make(t,src,n,vals),t*.02,yes,yes)
        if not 1<=t<=n:assert not reasons or (src=='whole' and t==n+1 and reasons==('sequence',))
        else:assert {'whole':'sequence','imu':'imu_us','joint':'servo_missing'}[src] in reasons
        if t>0:
            trace.append(dict(source=src,length=n,relative=t,errors=','.join(reasons),votes=state.votes.item(),streak=state.good.item()))
            if state.good.item():return t-1,trace
    raise ValueError('incomplete recovery')
def sequential(start,src,n,votes,gate,vals):
    # Check every time step in order without looking at a later frame.
    state=History(896);first=np.full(896,51)
    for k in range(399,601):
        i=k-start+1
        _,accept=state.add(make(i,src,n,vals),k*.02,votes[k-399],gate[k-401] if k>=401 else np.zeros(896,bool))
        first[(first==51)&accept]=k-550
    return first
def main():
    ref=checked(out.parent/batch['reference']/'states.npz',batch['ref_sha'])
    with np.load(ref) as z:foot=z['feet'][:,52:].transpose(2,0,1,3).reshape(-1,2).all(-1)
    with (archive/'positions.csv').open() as f:prior=list(csv.DictReader(f))
    summary=[];events=[];timeline=[];totals=[];checked_rows=0
    for role in roles:
        z=load(role);votes=foot[z['neighbors']].all(-1)
        gate=z['gate'];judge=gate&votes[:-2]&votes[1:-1]&votes[2:]
        truth=z['flags']==15
        # Index by earliest eligible window start. The independent implementation
        # above uses monotonically increasing packet reception times instead.
        scan=lambda x:np.lib.stride_tricks.sliding_window_view(x,150,axis=0).all(-1)
        pred=scan(judge);valid=scan(truth)
        first=np.full((201,896),51)
        for k in range(50,-1,-1):first[k]=np.where(pred[k],k,first[k+1])
        values=np.zeros((3,15))
        for r,key in enumerate(('angles','velocities','previous_target')):
            values[r,list(INDEX)]=np.rad2deg(z[key][0,584].astype(float))
        values=values.ravel().tolist()
        for src in ('imu','joint','whole'):
            for n in (1,2,3):
                skip,trace=lag(src,n,values)
                if role==roles[0]:timeline.extend(trace)
                starts=[x for x in prior if x['role']==role and x['source']==src and int(x['length'])==n]
                assert len(starts)==150-n
                block=[]
                for x in starts:
                    k=int(x['step']);i=k-401
                    old=first[i+n+(0 if src=='imu' else 2)]
                    now=first[i+skip]
                    assert np.all(now>=old)
                    if k in {402,407,408,409,414,424,449-skip,450-skip,451-skip,452-skip,551-n}:
                        np.testing.assert_array_equal(sequential(k,src,n,votes,gate,values),now)
                        checked_rows+=896
                    def wrong(v):return (v<=50)&~valid[np.minimum(v,50),np.arange(896)]
                    bad=wrong(now);oldbad=wrong(old)
                    assert int(oldbad.sum())==int(x['new_window_fp']) and int((old<=50).sum())==int(x['fresh_by600'])
                    for w in np.flatnonzero(bad):
                        j=now[w];lost=401+j+np.flatnonzero(~truth[j:j+150,w])[0]
                        events.append(dict(role=role,source=src,length=n,start=k,world=w,end=550+j,first_bad=lost))
                    block.append(dict(role=role,source=src,length=n,start=k,skip=skip,
                      prior_ready=(old<=50).sum(),prior_wrong=oldbad.sum(),ready=(now<=50).sum(),wrong=bad.sum(),
                      delayed=((old<now)&(now<=50)).sum(),expired=((old<=50)&(now==51)).sum(),pending=(now==51).sum()))
                summary+=block
                sums={key:sum(x[key] for x in block) for key in ('prior_ready','prior_wrong','ready','wrong','delayed','expired','pending')}
                assert sums['ready']+sums['pending']==len(block)*896
                totals.append(dict(role=role,source=src,length=n,earliest_ms=(1+skip)*20,last_start=max(x['start'] for x in block if x['ready']),**sums))
    assert len(summary)*896==2386944
    for key,v in [('recovery',totals),('positions',summary),('wrong',events),('packets',timeline)]:emit(key,v)
    print('Verified 2386944 recovery cases,',checked_rows,'by packet-by-packet simulation and',len(events),'false confirmations')
if __name__=='__main__':main()
