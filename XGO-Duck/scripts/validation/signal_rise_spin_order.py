"""A retrospective screen, with only feedback available by the current decision as input."""
from verify_rise_spin_steps import *
out=root/'records/reports/rise-spin-order'
common.out=out
with (out/'unloaded.csv').open() as f:
    zero={(r['schedule'],r['arm']):r for r in csv.DictReader(f)}
signal=[];rows=[];examples=[]
for folder,variant in [('rise-spin-steps','ABBA'),('rise-spin-order','BAAB')]:
    path=out.parent/folder
    meta=json.loads((path/'receipt.json').read_bytes())
    data=arrays(path/'677.npz',meta['trace'])
    for name in meta['arms']:
        j=order.index(name);key=dict(schedule=variant,arm=name)
        obs=data['obs'][j].astype(float)
        gravity=-obs[:,3:6]
        sensed=(obs[:,:3]*gravity).sum(-1)/norm(gravity)
        # The previous/current readings suffice for the decision, even at k=401.
        flags=(sensed[44:69]<-1.) & (sensed[45:70]<-1.)
        alarms=401+np.flatnonzero(flags)
        for k in range(401,426):
            i=k-356
            signal.append(dict(**key,k=k,spin=sensed[i],age=data['ages'][j,i,0],
                previous=sensed[i-1],alert=int(flags[k-401])))
        case=zero.get((variant,name))
        on=4*int(case['index']) if case else None
        kind='none' if not case else ('long' if int(case['duration_ms'])>=20 else 'brief')
        early=[] if not case else [k for k in alarms if 0<on-(k-356)*20<=40]
        rows.append(dict(**key,kind=kind,first=int(alarms[0]) if len(alarms) else '',count=len(alarms),
                 in_window=int(bool(early)) if case else '',lead_ms=on-(early[0]-356)*20 if early else ''))
        if case:
            i=(on-40)//20
            assert 40<=on-i*20<60
            examples.append(dict(**key,kind=kind,k=356+i,lead_ms=on-i*20,gyro_age=data['ages'][j,i,0],
                    gravity_age=data['ages'][j,i,1],estimated_spin=sensed[i],prior_spin=sensed[i-1],
                    left_knee=obs[i,9]+cfg['home'][3],right_knee=obs[i,18]+cfg['home'][12],
                    left=data['loads'][j,i,1],right=data['loads'][j,i,2],alert=int(flags[i-45])))
for file,data in [('signal',signal),('warnings',rows),('available',examples)]:common.emit(file,data)
print('Verified',len(signal),'causal input checks and',len(examples),'pre-event readings')
