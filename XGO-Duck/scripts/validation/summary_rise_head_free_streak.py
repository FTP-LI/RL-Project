"""Read each cause of a failed hold and compare at matched command times."""
from pathlib import Path
import csv,numpy as np,sys
out=Path(__file__).resolve().parents[2]/'records/reports/rise-head-free-streak'
with np.load(out/'conditions.npz') as z:d=dict(z)
with (out/'worlds.csv').open() as f:data=list(csv.DictReader(f))
fixed={int(r['world']) for r in data if r['fixed']=='1'}
assert len(fixed)==8
all_ids=sorted(fixed|{int(r['world']) for r in data if r['planned']=='1'})
def check(file,items):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
            w.writeheader();w.writerows(items)
    with (out/file).open() as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in items]
paths=[];episodes=[]
for i,role in enumerate(d['arms']):
    for w in all_ids:
        sample=next(r for r in data if r['role']==role and int(r['world'])==w)
        flags=d['flags'][i,300:450,w]
        assert int(sample['terminal'])==int(not flags.any())
        failed=np.flatnonzero(flags)
        cause={}
        for n,k in enumerate(d['conditions']):
            cause[k]=int(np.count_nonzero(flags&(1<<n)))
        paths.append(dict(role=role,world=w,fixed=int(w in fixed),entry=sample['entry'],stable=int((flags==0).sum()),
            first=401+int(failed[0]) if len(failed) else '',last=401+int(failed[-1]) if len(failed) else '',**cause,roll=sample['roll'],passed=sample['complete']))
        for t in failed:
            episodes.append(dict(role=role,world=w,k=401+int(t),failed='|'.join(name for n,name in enumerate(d['conditions']) if flags[t]&(1<<n))))
check('hold.csv',paths);check('missed.csv',episodes)
print('Checked',len(paths),'world summaries and',len(episodes),'missed packets')
