"""Align measured joint/command traces with a causal second warning. Labels never enter the detector."""
from core_rise_first_hundred import sha,checked,arrays,root,np,sys,json,csv,io
import core_rise_first_hundred as common
out=root/'records/reports/rise-second-spin'
common.out=out
raw=root/'records/evaluations'/out.name
cfg=json.loads((root/'configs/experiments/rise_second_spin.json').read_bytes())
assert (cfg['alarm'],cfg['gap'],cfg['duration_ms'])==(-1.,.24,20)
assert common.cfg['names'][3]=='left_knee'
home=np.array(cfg['home'],float)
names=common.cfg['names']
def norm(v):return np.linalg.norm(v,axis=-1)
def read(path):return json.loads(path.read_bytes())
def labels(rate,angles,last):
    """Only past targets and observations available by this tick are allowed here."""
    active=False;starts=[];flags=[]
    for t in range(45,70):
        on=bool(rate[t-1]<cfg['alarm'] and rate[t]<cfg['alarm'])
        if on and not active:starts.append(t)
        gap=angles[t]-last[t]
        flags.append(bool(on and not active and len(starts)==2 and gap>=cfg['gap']))
        active=on
    return starts,flags
def loss(left):
    # First run intersecting the 125-solve label window. Do not count a gap
    # already active at the left boundary as an anticipatable event.
    assert left.shape==(350,) and np.isfinite(left).all() and (left>=0).all()
    idx=np.flatnonzero(left[220:345]==0)
    if not len(idx):return None,None,'none'
    n=220+int(idx[0]);end=n
    while end<len(left) and left[end]==0:end+=1
    if n==220 and left[219]==0:return n,4*(end-n),'ongoing'
    duration=4*(end-n)
    return n,duration,('long' if duration>=cfg['duration_ms'] else 'brief')
def measure(variant,key,world,obs,last,left):
    up=-obs[:,3:6].astype(float)
    sensor=(up*obs[:,:3]).sum(-1)/norm(up)
    assert np.isfinite(sensor).all()
    joint=obs[:,9].astype(float)+home[3]
    starts,flags=labels(sensor,joint,last)
    second=starts[1] if len(starts)>1 else None
    n,duration,kind=loss(left)
    trigger=any(flags)
    assert not trigger or flags[second-45]
    lead=None if n is None or second is None else 4*n-20*second
    positive=kind=='long'
    early=bool(trigger and positive and lead>0)
    return dict(schedule=variant,arm=key,world=world,kind=kind,
          first=356+starts[0] if starts else '',second=356+second if second else '',
          observed=joint[second] if second else '',previous=last[second] if second else '',
          gap=joint[second]-last[second] if second else '',trigger=int(trigger),
          zero_ms=duration if n is not None else '',onset_ms=4*n if n is not None else '',
          lead_ms=lead if lead is not None else '',early=int(early),
          false_alarm=int(trigger and kind in ('brief','none')),miss=int(positive and not early)),sensor
def detail(folder,variant):
    rec=read(folder/'receipt.json')
    if folder!=out:
        for f in (folder/'receipt.json',folder/'677.npz'):
            checked(f,cfg['sources'][f.relative_to(root).as_posix()])
    z=arrays(folder/'677.npz',rec['trace'])
    ids=[f'{i}-{role}' for i in (1,2) for role in rec['order']]
    for key in rec['arms']:
        j=ids.index(key)
        obs=z['obs'][j].astype(float);prev=z['prev'][j].astype(float)
        q=z['q'][j].astype(float);v=z['v'][j].astype(float)
        sent=z['received'][j].astype(float);s=z['sub'][j].astype(float)
        row,spin=measure(variant,key,677,obs,prev[:,3],s[:,83])
        np.testing.assert_array_equal(z['start_q'][j,rec['worlds'].index(677)],q[0])
        np.testing.assert_allclose(prev[1:],sent,atol=2e-5,rtol=0)
        stable=0
        with (folder/'scores.csv').open() as f:
            score=next(x for x in csv.DictReader(f) if x['arm']==key)
            stable=int(score['stable'])
        results.append(dict(**row,stable=stable))
        if not row['second']:continue
        origin=row['second']-356
        for t in range(origin-5,origin+11):
            tag=dict(schedule=variant,arm=key,kind=row['kind'],k=t+356,ms=(t-origin)*20)
            a,b,c,d=q[t,3:7];vertical=np.array([2*(b*d-a*c),2*(a*b+c*d),1-2*(b*b+c*c)])
            actual=v[t,3:6]@vertical/norm(vertical)
            state=dict(**tag,left=z['loads'][j,t,1],right=z['loads'][j,t,2],height=q[t,2],vz=v[t,2],
                spin=actual,sensed=spin[t],age=z['ages'][j,t,0],previous=prev[t,3],observed=obs[t,9]+home[3],
                measured=q[t,10],gap=obs[t,9]+home[3]-prev[t,3],true_gap=q[t,10]-prev[t,3],
                velocity=v[t,9],target=sent[t,3],increment=sent[t,3]-prev[t,3])
            timeline.append(state)
            for h,joint in enumerate(names):
                joints.append(dict(**tag,joint=joint,previous=prev[t,h],observed=obs[t,6+h]+home[h],measured=q[t,7+h],
                    velocity=v[t,6+h],target=sent[t,h],increment=sent[t,h]-prev[t,h],response=q[t+1,7+h]-q[t,7+h]))
def run():
    detail(out.parent/'rise-spin-steps','ABBA');detail(out.parent/'rise-spin-order','BAAB')
    with checked(out.parent/'rise-spin-order/signal.csv',cfg['sources']['records/reports/rise-spin-order/signal.csv']).open() as f:
        markers=list(csv.DictReader(f))
    for row in results:
        alarms=[int(x['k']) for x in markers if x['schedule']==row['schedule'] and x['arm']==row['arm'] and x['alert']=='1']
        starts=[t for t in alarms if t-1 not in alarms]
        assert row['second']==(starts[1] if len(starts)>1 else '')
    assert sum(bool(r['second']) for r in results)==4
    detail(out,'ABAB')
    for k,items in [('cases',results),('aligned',timeline),('joints',joints)]:common.emit(k,items)
    print('Verified',len(results),'replays,',len(timeline),'aligned states and',len(joints),'joint readings')
results=[];timeline=[];joints=[]
if __name__=='__main__':run()
