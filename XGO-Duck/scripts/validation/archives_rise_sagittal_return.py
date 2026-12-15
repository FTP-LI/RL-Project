"""Audit the frozen direction rule on all remaining matched full archives with public masks."""
from screen_rise_sagittal_return import *
folders="""blend-ramp entry-tilt entry-wait head-free-streak hip-slew knee-balance knee-clock pitch-guard
pitch-memory pitch-only pitch-sum restore-steps support-delay wait-confirm wait-floor""".split()
roles=['selected-first','selected-repeat']
ids=[167,223,235,297,346,352,439,465,677,836]
fixed={152,176,223,297,404,428,439,677}
if '--export' in sys.argv:
    meta=read(root/'project.json')['goal_execution']
    signal=[];entries=[];hashes={};same=None
    for f in folders:
        name='rise-'+f;d=root/'records/evaluations'/name
        link=meta[name.replace('-','_')];m=read(checked(d/'collection.json',link['collection_sha256']))
        assert not m['learning_updates'] and not m['reserved_seed_used']
        hashes[name]=dict(meta=link['collection_sha256'],masks=sha(out.parent/name/'conditions.npz'))
        for role in roles:
            packet=m['early_restore'][role]
            assert packet['physical']['physical']['counters']==[175,875]
            if same is None:same=packet
            assert same==packet,(name,role)
            b=m['branches'][role]
            orig=checked(d/role/'pre-roll-standing.npz',b['standing_sha256'])
            logs=read(checked(d/role/'pivot-journal/dwell-events.json',b['dwell-events.json']))
            assert set(map(int,logs))==set(ids)
            with np.load(orig) as z:
                sig=z['actor_input'][230:301,ids,3:6]
                goals=z['actual_target'][229:301,ids,13]
                assert sig.shape==(71,10,3)
                signal.append(np.concatenate([sig,np.diff(goals,axis=0)[:,:,None]],axis=2))
            entries.append([next((r['control'] for r in logs[str(w)] if r['entry']),-1) for w in ids])
            hashes[name][role]=[b['standing_sha256'],b['dwell-events.json']]
    np.savez_compressed(out/'archives.npz',measure=signal,entry=entries)
    (out/'archives.json').write_bytes((json.dumps(dict(hash=sha(out/'archives.npz'),proof=same,source=hashes),indent=2)+'\n').encode())
meta=read(out/'archives.json')
z=arrays(out/'archives.npz',meta['hash'])
details=[];overview=[]
for i,f in enumerate(folders):
    name='rise-'+f
    a=arrays(out.parent/name/'conditions.npz',meta['source'][name]['masks'])
    assert a['arms'].tolist()[:2]==roles
    labels=a['flags'][:2,-150:,:]
    assert labels.shape==(2,150,896)
    both=fixed.copy();hits=fixed.copy();up=fixed.copy()
    for j,role in enumerate(roles):
        stable=(labels[j]==0).sum(0)
        both&=set(np.flatnonzero(stable<150));seen=set();positive=set()
        for k,w in enumerate(ids):
            e=int(z['entry'][2*i+j,k])
            sig=z['measure'][2*i+j,:,k].astype(float)
            pitch=np.degrees(np.arctan2(sig[:,0],-sig[:,2]))
            assert e==-1 or e+29>=330
            trigger=next((t for t in range(e+30,401) if pitch[t-331:t-329].min()>=10),'') if e>=0 else ''
            inc=''
            if trigger:
                seen.add(w)
                inc=next((t for t in range(trigger,min(trigger+5,401)) if pitch[t-331:t-329].min()>=10 and sig[t-330,3]>2e-5),'')
                if inc:positive.add(w)
            details.append(dict(source=name,role=role,world=w,entry=e if e>=0 else '',hit=trigger,
                  positive=inc,stable=int(stable[w])))
        hits&=seen;up&=positive
    def fmt(s):return ' '.join(str(w) for w in sorted(s))
    overview.append(dict(source=name,missed=fmt(both),both_warn=fmt(both&hits),both_positive=fmt(both&up),
         possible=len(both&up)))
common.emit('archive-cases',details);common.emit('archive-pairs',overview)
print('All, passed, warned, warned passes, possible pairs',len(details),sum(r['stable']==150 for r in details),
  sum(bool(r['hit']) for r in details),sum(bool(r['hit']) and r['stable']==150 for r in details),sum(r['possible']>=2 for r in overview))
