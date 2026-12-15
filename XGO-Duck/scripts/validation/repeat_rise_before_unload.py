"""Quantify changes when two original runs are compared against another unchanged pair."""
from screen_rise_before_unload import *
from itertools import permutations
from collections import Counter
sets={};details=[];cross=[];fixed=set(cfg['screen']['fixed'])
def compact(m):return set(np.flatnonzero(m).tolist())
for name,info in archive['source'].items():
    m=arrays(prior.parent/name/'conditions.npz',info['masks'])
    assert m['arms'].tolist()[:2]==['selected-first','selected-repeat']
    flags=m['flags'][:2]
    assert flags.shape==(2,450,896)
    good=flags==0
    cumulative=np.cumsum(np.pad(good.astype(int),((0,0),(1,0),(0,0))),axis=1)
    timely=(cumulative[:,150:]-cumulative[:,:-150]==150).any(axis=1)
    terminal=good[:,-150:].all(axis=1)
    both=timely&terminal&m['roll'][:2].astype(bool)
    x,y=map(compact,both)
    sets[name]=(x,y)
    details.append(dict(source=name,pass_a=len(x),pass_b=len(y),difference=len(x^y),
        fixed_switch=fmt(fixed&(x^y)),switch=fmt(x^y),missing=fmt(fixed-x-y),available=len(fixed-x-y)))
for a,b in permutations(sets,2):
    x,y=sets[a];u,v=sets[b]
    gained=(fixed-x-y)&u&v
    lost=(x|y)-(u&v)
    cross.append(dict(first=a,second=b,gained=fmt(gained),n_gained=len(gained),lost=fmt(lost),
        n_lost=len(lost),fixed_lost=fmt(fixed&lost)))
assert len(details)==15 and len(cross)==210
common.emit('repeats',details);common.emit('unchanged',cross)
print('available',Counter(t['available'] for t in details),'different',Counter(t['difference'] for t in details))
print('gains without action',Counter(t['n_gained'] for t in cross),'retain',sum(t['n_lost']==0 for t in cross),
      'retain if >=2',sum(t['n_lost']==0 and t['n_gained']>=2 for t in cross))
print('changed',Counter(int(w) for t in details for w in t['switch'].split()))
