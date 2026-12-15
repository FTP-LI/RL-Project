"""Regenerate all hold counts from per-step condition flags. Uses only the public record."""
import numpy as np,csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-sagittal-return'
with np.load(out/'conditions.npz') as z:
    masks=z['flags']
    arms=z['arms'].tolist()
    roll=z['roll']
    names=z['conditions'].tolist()
assert masks.shape==(4,450,896) and len(names)==7 and roll.shape==(4,896)
ok=masks==0
with (out/'worlds.csv').open() as f:worlds=list(csv.DictReader(f))
with (out/'focus.csv').open() as f:focus=list(csv.DictReader(f))
for i,r in enumerate(arms):
    passed=ok[i].astype(int)
    c=np.vstack((np.zeros(896,int),passed.cumsum(0)))
    timely=(c[150:]-c[:-150]==150).any(0)
    terminal=passed[-150:].all(0)
    for key,values in [('timely',timely),('terminal',terminal),('roll',roll[i]),('complete',timely&terminal&roll[i])]:
        ref=sorted([v for v in worlds if v['role']==r],key=lambda k:int(k['world']))
        np.testing.assert_array_equal(values,[int(v[key]) for v in ref])
    for v in focus:
        if v['role']==r:assert int(v['stable_controls'])==int(passed[-150:,int(v['world'])].sum())
    print(r,'stable',int(terminal.sum()),'timely',int(timely.sum()),'admitted',int(roll[i].sum()))
print('Verified',int(ok.size),'scored samples')
