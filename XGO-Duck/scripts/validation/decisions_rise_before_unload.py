"""Separate requested, allowed, physically delivered and fully recovered actions."""
from extract_rise_before_unload import *
from collections import Counter
groups=['selected-first','selected-repeat','phase-a','phase-b']
fixed=cfg['screen']['fixed']
records=rows(out/'commands.csv')
index={(r['role'],int(r['world'])):r for r in rows(out/'worlds.csv')}
m=read(out/'packet.json')
a=arrays(out/'poses.npz',m['pose_sha256'])
with np.load(out/'conditions.npz') as file:
    assert file['arms'].tolist()==groups
    flags=file['flags'][:,-150:]
    names=file['conditions'].tolist()
summary=[];detail=[]
for i,role in enumerate(groups):
    for j,w in enumerate(ids):
        state=index[role,w]
        t=[r for r in records if r['role']==role and int(r['world'])==w]
        assert len(t)==101
        changed=[int(r['k']) for r in t if abs(float(r['normal'])-float(r['received']))>2e-5]
        entry=int(state['entry']) if state['entry'] else -1
        u=np.array([float(r['normal']) for r in t])
        age=np.arange(330,431)-entry
        # Directly find the first two consecutive increments with opposite signs.
        hits=np.flatnonzero((np.diff(u)[:-1]>2e-5)&(np.diff(u)[1:]< -2e-5)&(age[2:]>=12)&(age[2:]<=33))+2
        n=int(hits[0]) if len(hits) else None
        assert [k for k,r in enumerate(t) if int(r['first'])]==([] if n is None else [n])
        r=t[n] if n is not None else {}
        gate='no_entry' if entry<0 else 'no_reversal' if not r else 'early' if age[n]<30 else (
            'low_pitch' if float(r['pitch'])<5 else 'head' if int(r['head']) else 'feet'
            if min(float(r['left']),float(r['right']))<.1 else 'eligible')
        assert (gate=='eligible')==any(int(s['eligible']) for s in t)
        assert changed==([n+330] if i>=2 and gate=='eligible' else [])
        missed=np.flatnonzero(flags[i,:,w])
        reason='' if not len(missed) else ' '.join(name for l,name in enumerate(names) if int(flags[i,missed[0],w])&(1<<l))
        summary.append(dict(role=role,world=w,entry=entry,k=r.get('k',''),age=r.get('age',''),
            pitch=r.get('pitch',''),gate=gate,changed=int(bool(changed)),stable=150-len(missed),
            first_lost=401+int(missed[0]) if len(missed) else '',reasons=reason,complete=state['complete']))
        if not r:continue
        q=a['q'][i,:,j,9].astype(float)
        for d in (-3,-2,-1,0,1,2,3,5,10):
            s=t[n+d];theta=q[n+d]
            assert abs(theta-float(s['angle']))<1e-6
            detail.append(dict(role=role,world=w,k=s['k'],ms=d*20,first_turn=n+330,gate=gate,
                pitch=s['pitch'],left=s['left'],right=s['right'],previous=s['previous'],normal=s['normal'],
                received=s['received'],gap=float(s['received'])-theta,angle=theta,rate=s['velocity'],motion=theta-q[n]))
common.emit('decisions',summary);common.emit('around-turn',detail)
print('Reasons',dict(Counter(r['gate'] for r in summary)))
for role in groups:
    arm=[r for r in summary if r['role']==role]
    print(role,'eligible',[r['world'] for r in arm if r['gate']=='eligible'],'changed',[r['world'] for r in arm if r['changed']])
