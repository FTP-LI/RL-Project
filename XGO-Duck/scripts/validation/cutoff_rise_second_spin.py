"""Check whether any alert can still affect an intact score window. One action precedes its measured result."""
from screen_rise_second_spin import *
from verify_rise_spin_steps import scores
common.out=out
batch=out.parent/'rise-knee-batch'
with (batch/'worlds.csv').open() as fh:worlds={(r['role'],int(r['world'])):r for r in csv.DictReader(fh)}
with np.load(batch/'conditions.npz') as z:
    masks,arms,conditions=z['flags'],z['arms'].tolist(),z['conditions'].tolist()
    assert masks.shape==(4,450,896) and len(conditions)==7
fixed=sorted(int(w) for (role,w),r in worlds.items() if role==arms[0] and int(r['fixed']))
assert fixed==[152,176,223,297,404,428,439,677]
def causes(flag):return '+'.join(s for i,s in enumerate(conditions) if flag&(1<<i))
def describe(flags):
    bad=np.flatnonzero(flags)
    return dict(first_bad=int(bad[0])+401 if len(bad) else '',last_bad=int(bad[-1])+401 if len(bad) else '',
                latest_action=int(bad[0])+400 if len(bad) else '',stable=int((flags==0).sum()),
                start_failed=causes(flags[0]),speed_only=int((flags==2).sum()))
panel=[];ceiling=[]
for j,role in enumerate(arms):
    flags=masks[j,-150:,:]
    for w in range(896):assert (flags[:,w]==0).all()==bool(int(worlds[role,w]['terminal']))
    for w in fixed:
        row=worlds[role,w]
        panel.append(dict(role=role,world=w,delivered=row['delivered'],complete=row['complete'],**describe(flags[:,w])))
for w in fixed:
    ref=[r for r in panel if r['world']==w]
    eligible=all(not int(x['complete']) for x in ref[:2])
    for k in (399,400,401,407,411,415):
        # A command at k can affect k+1 onward. Never erase an already-scored sample.
        possible=eligible and all(not np.any(masks[j,300:300+max(0,k-400),w]) for j in (2,3))
        ceiling.append(dict(world=w,k=k,both_originals_failed=int(eligible),both_windows_still_intact=int(possible)))
with (out/'cases.csv').open() as f:cases=list(csv.DictReader(f))
local=[]
for folder,variant in [('rise-spin-steps','ABBA'),('rise-spin-order','BAAB'),('rise-second-spin','ABAB')]:
    home=out.parent/folder;m=read(home/'receipt.json');z=arrays(home/'677.npz',m['trace'])
    roles=[f'{i}-{role}' for i in (1,2) for role in m['order']]
    for j,key in enumerate(roles):
        r=next(x for x in cases if x['schedule']==variant and x['arm']==key)
        flags=scores(z['q'][j],z['v'][j],z['feet'][j])
        bits=sum((~flags[f])[-150:].astype(int)<<conditions.index('speed' if f=='rate' else 'joint' if f=='joints' else f) for f in flags)
        rec=describe(bits)
        assert rec['stable']==int(r['stable'])
        second=int(r['second']) if r['second'] else None
        local.append(dict(schedule=variant,arm=key,second=r['second'],trigger=r['trigger'],
                     already_failed=int(bool(np.any(bits[:second-400]))) if second else '',**rec))
for file,seq in [('fixed',panel),('ceiling',ceiling),('cutoff',local)]:common.emit(file,seq)
print('Verified',len(worlds),'full-batch flags,',len(panel),'fixed records and',len(local),'local scoring windows')
