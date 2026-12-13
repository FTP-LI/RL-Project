"""Check only the native pair and its contact-only sorted counterpart. No cross-pair scoring."""
from pathlib import Path
import json,csv
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-contact-order'
src=root/'records/evaluations'/out.name
spec=json.loads((root/'configs/experiments/rise_contact_order.json').read_bytes())
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
runs={}
for tag in spec['arms']:
    if tag.startswith('ordered-'):
        proof=json.loads((src/tag/'permutation.json').read_bytes())
        assert proof==dict(solves=5,worlds=896,faults=0,original_graph=True)
    with np.load(src/(tag+'.npz')) as z:runs[tag]=dict(z)
    for k,v in runs[tag].items():
        if k.startswith(('restore_','pre1_')):np.testing.assert_array_equal(v,runs['first'][k])
stats=[];angles=[];pairs=[]
for mode,prefix in [('original',''),('ordered','ordered-')]:
    x,y=[runs[prefix+name] for name in ['first','repeat']]
    for j in range(1,6):
        label='post'+str(j)+'_'
        rates=[z[label+'qvel'][:,3:6].astype(float) for z in [x,y]]
        delta=abs(rates[0]-rates[1]).max(1)
        assert delta.shape==(896,)
        for w,d in enumerate(delta):
            angles.append(dict(mode=mode,ms=j*4,world=w,delta=d))
        stats.append(dict(mode=mode,ms=j*4,any=int((delta>0).sum()),over=int((delta>2e-5).sum()),max_delta=delta.max(),median=np.median(delta)))
    for w in spec['fixed']:
        pre='post1_'+str(w)+'_'
        def rows(z):
            keys=['row_type','row_J','row_D','row_aref','row_vel']
            n=len(z[pre+'row_type'])
            all_rows=[tuple(float(v) for k in keys for v in np.ravel(z[pre+k][i])) for i in range(n)]
            contact=set(z[pre+'efc_address'].ravel().tolist())-{-1}
            assert all(0<=i<n for i in contact)
            return [[v for i,v in enumerate(all_rows) if (i in contact)==flag] for flag in (False,True)]
        for name,first,second in zip(('other','contact'),rows(x),rows(y)):
            assert sorted(first)==sorted(second)
            assert sorted(first)==sorted(rows(runs['first'])[int(name=='contact')])
            pairs.append(dict(mode=mode,world=w,kind=name,count=len(first),changed=sum(l!=r for l,r in zip(first,second))))
save('summary.csv',stats);save('rotation.csv',angles);save('order.csv',pairs)
print([(x['mode'],x['ms'],x['over']) for x in stats])
for x in pairs:
    if x['mode']=='ordered' and x['kind']=='contact':assert not x['changed'],x
