"""Compare the restored native 4-ms solves. Canonicalization is offline, never sent to the solver."""
from pathlib import Path
import numpy as np,csv
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-first-solver'
source=root/'records/evaluations'/out.name
a,b=[dict(np.load(source/(role+'.npz'))) for role in ('first','repeat')]
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
worlds=[152,176,223,297,404,428,439,677]
main=[];detail=[];aligned=[];pairs=[]
for tag in ['restore']+[p+str(i) for i in range(1,6) for p in ('pre','post')]+['refresh']:
    for key in ['qpos','qvel','qacc','qacc_warmstart','ctrl','qfrc_smooth','qfrc_actuator','qfrc_constraint','solver_niter','nefc','qfrc_applied','xfrc_applied']:
        v=[d[tag+'_'+key].astype(float).reshape(896,-1) for d in (a,b)]
        diff=abs(v[0]-v[1])
        if key=='qvel':
            ang=diff[:,3:6].max(1)
            main.append(dict(tag=tag,field='body_rotation',any=int((ang>0).sum()),above_2e_5=int((ang>2e-5).sum()),maximum=ang.max()))
            for w in worlds:
                l=int(diff[w,3:6].argmax())+3
                detail.append(dict(tag=tag,field='body_rotation',world=w,component=l,first=v[0][w,l],repeat=v[1][w,l],delta=ang[w]))
        maximum=diff.max(1)
        if tag in ('restore','pre1'):assert not maximum.any()
        main.append(dict(tag=tag,field=key,any=int((maximum>0).sum()),above_2e_5=int((maximum>2e-5).sum()),maximum=maximum.max()))
        for w in worlds:
            j=int(diff[w].argmax())
            detail.append(dict(tag=tag,field=key,world=w,component=j,first=v[0][w,j],repeat=v[1][w,j],delta=maximum[w]))
    if tag!='post1':continue
    for w in worlds:
        prefix=tag+'_'+str(w)+'_'
        x,y=[{k[len(prefix):]:v for k,v in d.items() if k.startswith(prefix)} for d in (a,b)]
        same=all(np.array_equal(x[k],y[k]) for k in ('geom','pos','dist'))
        def geometry(z):
            return sorted(map(tuple,np.column_stack([z[k] for k in ('geom','pos','dist')])))
        def order(z):
            keys=['row_type','row_J','row_D','row_aref','row_vel']
            seq=[tuple(float(v) for key in keys for v in np.ravel(z[key][i])) for i in range(len(z['row_type']))]
            # Equal input rows cannot be identified uniquely, so report their multiplicity.
            return seq,sorted(range(len(seq)),key=lambda i:seq[i])
        s,ix=order(x);t,iy=order(y)
        equal=sorted(s)==sorted(t)
        stat=dict(world=w,rows=len(s),contacts=len(x['geom']),same_contact_order=int(same),same_contact_geometry=int(geometry(x)==geometry(y)),same_raw_order=int(s==t),same_input_multiset=int(equal),duplicate_keys=len(s)-len(set(s)),moved='',force_max='')
        if equal:
            err=[]
            for i,j in zip(ix,iy):
                v,u=map(float,(x['row_force'][i],y['row_force'][j]))
                err.append(abs(v-u))
                aligned.append(dict(world=w,first_row=i,repeat_row=j,kind=x['row_type'][i],first=v,repeat=u,delta=abs(v-u)))
            stat.update(moved=sum(i!=j for i,j in zip(ix,iy)),force_max=max(err,default=0))
        pairs.append(stat)
        print(stat)
save('counters.csv',main);save('worlds.csv',detail);save('alignment.csv',pairs);save('rows.csv',aligned)
