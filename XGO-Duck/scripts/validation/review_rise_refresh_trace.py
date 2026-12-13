"""Separate solver, refresh, and next-input differences for a fixed control replay."""
from pathlib import Path
import csv,json
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-refresh-trace'
src=root/'records/evaluations'/out.name
spec=json.loads((root/'configs/experiments/rise_refresh_trace.json').read_bytes())
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
states=['qpos','qvel','qacc','qacc_warmstart','ctrl','qfrc_actuator','qfrc_constraint']
diff={};metrics=[];check=[];rows=[]
for mode,prefix in [('native',''),('sorted','ordered-')]:
    obs=[]
    for role in (prefix+'first',prefix+'repeat'):
        assert json.loads((src/role/'permutation.json').read_bytes())==dict(worlds=896,faults=0,original_graph=True,sorted_refresh=bool(prefix))
        with np.load(src/(role+'.npz')) as f:
            data={k:f[k] for k in f.files}
        obs.append(data)
        tags=list(data['tags'])
        assert len(tags)==45
        for k in range(176,180):
            n=(k-175)*5;i=tags.index('post'+str(n))
            assert tags[i+1]=='after'+str(k)
            for j in ([i,i+1] if k!=179 else [i]):
                for key in states:
                    dx=np.max(np.abs(data[key][j+1].astype(float)-data[key][j]),axis=1)
                    check.append(dict(role=role,k=k,start=tags[j],end=tags[j+1],field=key,changed=np.count_nonzero(dx),maximum=dx.max()))
    a,b=obs
    np.testing.assert_array_equal(a['tags'],b['tags'])
    for key in states+['rate']:
        x,y=[z[key] if key!='rate' else z['qvel'][:,:,3:6] for z in obs]
        delta=np.max(np.abs(x.astype(float)-y),axis=2)
        diff[mode+'_'+key]=delta
        for j,tag in enumerate(tags):
            z=delta[j]
            metrics.append(dict(mode=mode,tag=tag,field=key,changed=np.count_nonzero(z),above=int((z>2e-5).sum()) if key=='rate' else '',median=np.median(z),p95=np.quantile(z,.95),maximum=z.max()))
    for tag in tags:
        if not tag.startswith(('post','after')):continue
        for w in spec['fixed']:
            p=f'{tag}_{w}_'
            for group in ['contacts','other']:
                def table(z):
                    typ=z[p+'type'];ids=z[p+'id']
                    idx=np.flatnonzero((typ>=5)==(group=='contacts'))
                    pairs={}
                    for u,i in enumerate(idx):
                        if group=='contacts':
                            name=(*z[p+'geom'][u],*z[p+'pos'][u])
                        else:name=(typ[i],ids[i])
                        pairs.setdefault(name,[]).append(i)
                    return pairs
                left,right=table(a),table(b)
                matched=[(i,j) for name,ids in left.items() if name in right and len(ids)==len(right[name]) for i,j in zip(ids,right[name])]
                dx={}
                for key in ('J','aref','force'):
                    dx[key]=sum(not np.array_equal(a[p+key][i],b[p+key][j]) for i,j in matched)
                rows.append(dict(mode=mode,tag=tag,w=w,group=group,left=sum(map(len,left.values())),right=sum(map(len,right.values())),matched=len(matched),moved=sum(i!=j for i,j in matched),**dx))
save('boundary.csv',check);save('summary.csv',metrics);save('constraints.csv',rows)
np.savez_compressed(out/'differences.npz',tags=np.array(tags),**diff)
print(len(check),len(metrics),len(rows))
fixed=[]
for mode in ['native','sorted']:
    for w in spec['fixed']:
        for i,tag in enumerate(tags):
            fixed.append(dict(mode=mode,world=w,tag=tag,**{key:diff[mode+'_'+key][i,w] for key in states+['rate']}))
save('fixed.csv',fixed)
