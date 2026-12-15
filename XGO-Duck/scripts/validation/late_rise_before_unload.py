"""Quantify late first turns. Recompute all event locations directly from targets."""
from screen_rise_before_unload import *
z=dataset()
ts={(r['source'],r['role'],int(r['world'])):r for r in rows(out/'turns.csv') if r['rank']=='1'}
assert cfg['late']['age']==30 and cfg['late']['pitch']==5
items=[];pairs=[]
for threshold in (-180,5,10):
    for i,(source,role) in enumerate(runs):
        if i%2==0:
            upper=set(cfg['screen']['fixed']).intersection(ids);known=upper.copy()
        for j,w in enumerate(ids):
            score=int(z['stable'][i,j])
            e,v=signals(z,i,w)
            delta=v['left_hip_pitch_target']-v['left_hip_pitch_previous']
            n=np.flatnonzero((delta< -2e-5)&(np.roll(delta,1)>2e-5)&(step>=e+12)&(step<=e+33))
            t=ts.get((source,role,w))
            assert bool(len(n))==(t is not None)
            if t is None:
                upper.discard(w);known.discard(w);continue
            k=int(t['k']);n=int(n[0])
            assert step[n]==k
            pitch=v['pitch'][n]
            ok=k-e>=30 and pitch>=threshold
            if not ok or score==150 or not int(t['possible']):upper.discard(w)
            if not ok or score==150 or not int(t['known']):known.discard(w)
            if ok:
                items.append(dict(min_pitch=threshold,source=source,role=role,world=w,stable=score,k=k,age=k-e,
                    pitch=pitch,spin=v['spin'][n],rate=t['rate'],delta=delta[n],motion=t['motion'],
                    known=int(t['known']),possible=int(t['possible'])))
        if i%2:pairs.append(dict(min_pitch=threshold,source=source,arm='original' if i<32 else 'previous_probe',
                known=fmt(known),possible=fmt(upper),known_count=len(known),max_count=len(upper)))
    a=[t for t in items if t['min_pitch']==threshold and t['source']!=prior.name]
    print(threshold,len(a),*[sum(t[k] for t in a if not passed or t['stable']==150) for k in ('possible','known') for passed in (False,True)],
         *[sum(r[k]>=2 for r in pairs if r['min_pitch']==threshold and r['source']!=prior.name) for k in ('known_count','max_count')])
common.emit('late',items);common.emit('late-pairs',pairs)
# Reconcile the public selection receipt with the conditions that were frozen before the paired run.
selection=read(out/'selection.json')
check_input(root/'records/experiments/rise-before-unload/trial.md',selection['trial'])
check_input(out/'late-pairs.csv',selection['source'])
match=[t for t in pairs if t['source']!=prior.name and t['min_pitch']==5 and t['known_count']>=2]
hits=[t for t in items if t['source']!=prior.name and t['min_pitch']==5]
assert selection['pairs']==[t['source'] for t in match]
assert len(match)==selection['selected_pairs']==3 and all(t['known']=='297 439' for t in match)
assert len(hits)==56 and sum(t['known'] for t in hits)==31
assert sum(t['stable']==150 for t in hits)==selection['history_pass_alerts']==0
assert (z['stable'][:30]==150).sum()==selection['history_pass']==98
assert selection['historical']==z['stable'][:30].size==300
print('Verified 31 confirmed historical opportunities, 3 matched pairs, 0 of 98 stable paths warned')
