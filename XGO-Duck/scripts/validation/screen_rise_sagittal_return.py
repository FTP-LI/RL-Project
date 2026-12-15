"""Replay a directional test from the last two observed gravity projections, not the true pose."""
from analyze_rise_early_spin import *
import hashlib
prior=out
out=prior.parent/'rise-sagittal-return'
common.out=out
config=read(root/'configs/experiments/rise_sagittal_return.json')
for name,h in config['sources'].items():check_input(root/name,h)
check_input(root/'records/experiments/rise-sagittal-return/screen.md',config['alert']['plan'])
assert (config['alert']['age'],config['alert']['reads'],config['alert']['pitch'])==(30,2,10)
def axes(o):
    x=-o[:,3:6].astype(float)
    return np.degrees(np.arctan2(-x[:,0],x[:,2])),np.degrees(np.arctan2(x[:,1],x[:,2]))
def warn(o,start,entry):
    a,b=axes(o)
    assert start<=entry+29
    return next((k for k in range(entry+30,401) if min(a[k-start-1:k-start+1])>=10),'')
def archived():
    cache={}
    for r in rows(prior/'replays.csv'):
        f=out.parent/r['source'];key=r['arm'];w=int(r['world'])
        m=read(f/'receipt.json')
        if 'traces' in m:
            tag=next(t for t in m['traces'] if key.startswith(t+'-'))
            h=m['traces'][tag];j=m['snapshots'][tag].get('order',m.get('order')).index(key[len(tag)+1:])
        else:
            tag='677';h=m['trace'];j=[f'{b}-{role}' for b in (1,2) for role in m['order']].index(key)
        if h not in cache:cache={h:arrays(f/(tag+'.npz'),h)}
        z=cache[h];e=int(r['entry']);s=int(r['first']);a=401-s
        ident=hashlib.sha256(z['obs'][j,e+39-s:a,:3].tobytes()+b''.join(z[k][j,a:].tobytes() for k in ('q','v','feet'))).hexdigest()
        assert ident==r['digest']
        yield r,z,j,s,e
def main():
    table=[]
    for r,z,j,s,e in archived():
        o=z['obs'][j];a,b=axes(o);k=warn(o,s,e)
        table.append(dict(source=r['source'],arm=r['arm'],world=int(r['world']),entry=e,stable=int(r['stable']),
            hit=k,age=k-e if k else '',pitch=a[k-s] if k else '',side=b[k-s] if k else '',gyro=o[k-s,1] if k else ''))
    common.emit('history',table)
    for w in sorted({r['world'] for r in table}):
        t=[r for r in table if r['world']==w]
        print(w,len(t),sum(r['stable']==150 for r in t),sum(bool(r['hit']) for r in t),sum(bool(r['hit']) and r['stable']==150 for r in t))
if __name__=='__main__':main()
