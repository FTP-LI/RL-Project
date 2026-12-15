"""Decompose ground moments at each first crossing. No sorting by solver index."""
from core_rise_replay_momentum import *
def table(n):
    with (out/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def norm(a):return np.linalg.norm(a)
def parts(c,com,group):
    a=c[(c[:,0]==group)&(c[:,6]>0)]
    r=(a[:,1:4]-com)*1000
    F=a[:,4:7];N=F.copy();N[:,:2]=0
    P=N[:,2].sum()
    centroid=(r*N[:,2,None]).sum(0)/P if P else np.zeros(3)
    lever=np.cross(centroid,[0,0,1])
    shear=np.cross(r,F-N).sum(0)
    free=1000*a[:,7:10].sum(0)
    total=np.cross(r,F).sum(0)+free
    np.testing.assert_allclose(P*lever+shear+free,total,rtol=0,atol=1e-10)
    return r,P,lever,shear,free,total
def compare(a,b):
    x,p,u,s,f,m=a;y,q,v,t,g,n=b
    dist=cop=''
    if len(x)*len(y):
        h=np.linalg.norm(x[:,None,:2]-y[None,:,:2],axis=-1)
        dist=max(h.min(0).max(),h.min(1).max())
        cop=norm(v-u)
    # If a contact is absent, its whole normal moment is attributed to load.
    if not len(x):u=v
    if not len(y):v=u
    weight=(q-p)*(v+u)/2
    position=(p+q)*(v-u)/2
    total=n-m
    np.testing.assert_allclose(weight+position+(t-s)+(g-f),total,rtol=0,atol=1e-10)
    return dict(points1=len(x),points2=len(y),force1_N=p,force2_N=q,point_mm=dist,cop_mm=cop,
      load_mNm=norm(weight),position_mNm=norm(position),shear_mNm=norm(t-s),free_mNm=norm(g-f),
      total_mNm=norm(total),dx=total[0],dy=total[1],dz=total[2])
events=[];allpairs=table('momentum-pairs')
H=load(out/'momentum.npz',(out/'momentum.sha256').read_text().strip())
for t in tags:
    for mode in ['fixed','motor']:
        z=fixed(t) if mode=='fixed' else load(out/('motor-'+t+'.npz'),read(out/'motor.json')['traces'][t])
        data=z['contacts'].astype(float);com=z['com'].astype(float);L=H[t+'_'+mode]*1000
        for row in allpairs:
            if (row['tag'],row['mode'],row['kind'])!=(t,mode,'same'):continue
            x,y=[(int(row[k].split('-')[1])-1)*4+int(row[k].split('-')[2])-1 for k in ['one','two']]
            dh=L[y]-L[x]
            hit=onset(np.linalg.norm(dh[:int(row['n'])+1],axis=-1)>.01)
            assert str(hit)==row['first_H_001']
            times={24,32}
            if hit!='':times.add(hit-4)
            for ms in sorted(times):
                i=ms//4;vec=np.zeros(3);batch=[]
                for group,name in enumerate(('other','head','left','right')):
                    info=compare(*(parts(data[k,i],com[k,i],group) for k in (x,y)))
                    vec+=[info[k] for k in ['dx','dy','dz']]
                    if group or info['points1']+info['points2']:
                        batch.append(dict(tag=t,mode=mode,one=row['one'],two=row['two'],elapsed=ms,
                             first=int(ms+4==hit),region=name,**info))
                for b in batch:
                    b.update(net_mNm=norm(vec),H_before=norm(dh[i]),H_after=norm(dh[i+1]),
                        residual=norm(dh[i+1]-dh[i]-.004*vec))
                events+=batch
emit('distribution',events)
print('Verified',len(events),'region comparisons across 48 pairs')
