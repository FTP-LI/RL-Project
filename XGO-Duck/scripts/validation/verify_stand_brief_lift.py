"""Recount unchanged and screened decisions from time-aligned archived joint feedback."""
from extract_stand_brief_lift import *
import csv,io
def emit(name,seq):
    b=io.StringIO();w=csv.DictWriter(b,list(seq[0]),lineterminator='\n');w.writeheader()
    for x in seq:w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in x.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_bytes(b.getvalue().encode())
    assert f.read_text(encoding='utf8')==b.getvalue(),name
def windows(x):
    return np.lib.stride_tricks.sliding_window_view(x,150,axis=0).all(-1)
def counts(pred,truth):
    return dict(n=int(truth.size),actual=int(truth.sum()),accepted=int(pred.sum()),
                false_accept=int((~truth&pred).sum()),miss=int((truth&~pred).sum()))
data=dict(np.load(checked(out/'summary.npz',(out/'summary.sha256').read_text().strip())))
E=data['errors'];assert E.shape==(2,200,896) and E.min()>=0
ref=checked(out.parent/batch['reference']/'states.npz',batch['ref_sha'])
with np.load(ref) as z:book=z['feet'][:,52:].transpose(2,0,1,3).reshape(9000,2).all(-1)
flags=[];judges=[];gates=[]
for j,role in enumerate(roles):
    z=load(role);votes=book[z['neighbors']].all(-1)
    flags.append(z['flags']);gates.append(z['gate']);judges.append(votes[2:]&votes[1:-1]&votes[:-2]&z['gate'])
    for slot,k in enumerate((550,600)):
        a,b=norm(z['angles'][slot,:,ix].T,z['velocities'][slot,:,ix].T)
        # The score is a maximum; the component achieving it has a valid integer displacement.
        assert a.shape==(896,10)
        r=4095*b
        assert np.all((((r+E[j,k-401,:,None])%4096==0)|((r-E[j,k-401,:,None])%4096==0)).any(1))
bits=np.array(flags);truth=bits==15;judge=np.array(judges)
cut=int(E[0][truth[0]].max())
filtered=judge&(E<=cut)
def ticks(x):return float(x)/4096
changes=[];incorrect=[];stats=[];cost=[];events=[];joint=[];late=[]
for j,role in enumerate(roles):
    for i,w in np.argwhere(judge[j]&~filtered[j]):changes.append(dict(role=role,world=w,step=i+401,bits=bits[j,i,w],error=ticks(E[j,i,w])))
    actual=windows(truth[j]);original=windows(judge[j])
    for label,m in [('original',judge[j]),('screen',filtered[j])]:
        pred=windows(m)
        for metric,a,b in [('frame',m,truth[j]),('step550',pred[0],actual[0]),('window',pred,actual)]:
            stats.append(dict(role=role,method=label,scope=metric,limit=ticks(cut),**counts(a,b)))
        for k in range(51):
            late.append(dict(role=role,method=label,end=550+k,**counts(pred[k],actual[k])))
        for i,w in np.argwhere(pred&~actual):incorrect.append(dict(role=role,method=label,world=w,start=i+401,end=i+550))
        assert np.all(pred<=original)
    assert int((original&~actual).sum())==[0,59][j] and int((actual&~original).sum())==[0,2][j]
    for w,k in cfg['events']:
        i=k-401;lim=E[1,i,w]
        # A rule rejecting that score also rejects every accepted valid sample with score >= lim.
        affected=truth[j]&judge[j]&(E[j]>=lim)
        cost.append(dict(test_world=w,test_step=k,role=role,limit_exclusive=ticks(lim),affected_frames=affected.sum(),
            affected_worlds=affected.any(0).sum(),affected_windows=(actual&original&~windows(judge[j]&(E[j]<lim))).sum()))
rows=data['samples'].astype(np.int64);assert rows.shape==(60,34)
for event,(w,t) in enumerate(cfg['events']):
    section=rows[rows[:,0]==event]
    query=section[2,14:24];lib=data['references'][event].astype(np.int64)
    ids=np.flatnonzero(truth[0,t-401]);ids=ids[ids!=w]
    dist=((lib[ids]-query)**2).sum(1)
    peer=int(ids[dist.argmin()])
    assert bits[1,t-401,w] in (7,11)
    for n,(j,id0,group) in enumerate([(1,w,'repeat'),(0,w,'first'),(0,peer,'peer')]):
        for step,row in zip(range(t-2,t+3),section[n*5:n*5+5]):
            np.testing.assert_array_equal(row[:4],[event,j,id0,step])
            a,b,v=row[4:14],row[14:24],row[24:34]
            if step==t and j==0:np.testing.assert_array_equal(b,lib[id0])
            m=step-401;delta=(b-a)*4096-v*4095
            peak=int(abs(delta).argmax())
            assert abs(delta[peak])==E[j,m,id0]
            rec=dict(world=w,event=t,group=group,matched=id0,k=step)
            events.append(dict(**rec,bits=bits[j,m,id0],left=(bits[j,m,id0]>>2)&1,right=(bits[j,m,id0]>>3)&1,
               imu=int(gates[j][m,id0]),original=int(judge[j,m,id0]),screen=int(filtered[j,m,id0]),peak=batch['joint_names'][ix[peak]],
               error=ticks(abs(delta[peak])),joint_distance=np.linalg.norm(b-query)))
            for r in range(10):
                joint.append(dict(**rec,name=batch['joint_names'][ix[r]],prev=a[r],current=b[r],speed=v[r],
                       travel=b[r]-a[r],expected=ticks(v[r]*4095),difference=ticks(delta[r])))
for n,v in [('changes',changes),('incorrect',incorrect),('results',stats),('cost',cost),('cases',events),('joints',joint),('windows',late)]:emit(n,v)
print('Verified 358400 frames, 91392 windows per method, 600 joint records')
