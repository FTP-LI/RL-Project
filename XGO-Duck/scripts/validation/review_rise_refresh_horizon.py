"""Compare full 896-world native-refresh and ordered-refresh pairs for 125 controls."""
from pathlib import Path
import numpy as np,csv,json
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-refresh-horizon'
src=root/'records/evaluations'/out.name
spec=json.loads((root/'configs/experiments/rise_refresh_horizon.json').read_bytes())
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
counts=[];cases=[];matched={}
for mode,prefix in [('original',''),('ordered','ordered-')]:
    obs=[]
    for role in (prefix+'first',prefix+'repeat'):
        assert json.loads((src/role/'permutation.json').read_bytes())==dict(worlds=896,faults=0,original_graph=True,sorted_refresh=bool(prefix))
        with np.load(src/(role+'.npz')) as z:
            np.testing.assert_array_equal(z['control'],np.arange(176,301))
            obs.append((z['qvel'][:,:,3:6].astype(float),z['qpos'][:,:,7:].astype(float)))
    for name,i in [('rate',0),('angle',1)]:
        delta=abs(obs[0][i]-obs[1][i]).max(2)
        assert delta.shape==(125,896) and np.isfinite(delta).all()
        matched[mode+'_'+name]=delta
        for k,m in enumerate(delta,start=176):
            counts.append(dict(mode=mode,field=name,k=k,above=int((m>2e-5).sum()),median=np.median(m),p95=np.quantile(m,.95),maximum=m.max()))
            for w in spec['fixed']:
                cases.append(dict(mode=mode,field=name,k=k,world=w,delta=m[w]))
save('summary.csv',counts);save('fixed.csv',cases)
np.savez_compressed(out/'differences.npz',**matched)
for key,d in matched.items():
    print(key,'over',[int((d[k-176]>2e-5).sum()) for k in [176,200,250,300]],'median',np.median(d[-1]),'p95',np.quantile(d[-1],.95))
for w in spec['fixed']:
    print(w,[(key,round(float(d[-1,w]),7),int((d[:,w]>2e-5).sum())) for key,d in matched.items() if key.endswith('_rate')])
