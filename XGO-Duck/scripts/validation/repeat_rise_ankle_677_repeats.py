"""Compare repetitions within one command rule. Each ms value labels the START of a 4ms solve."""
from response_rise_ankle_677_repeats import out,read,load,emit,solve,rotation,np
meta=read(out/'receipt.json')
assert meta['order']==['original-a','alternate-a','alternate-b','original-b']
rows=[];summary=[]
for tag in meta['snapshots']:
    z=load(tag,meta)
    forces=[]
    for j in range(4):
        a=z['sub'][j]
        forces.append(solve(dict(q=a[:,:21],contacts=z['contacts'][j],count=z['count'][j],
            constraint=z['constraint'][j],com=z['com'][j],normal=z['load_newton'][j])))
    for name,j,h in [('original',0,3),('alternate',1,2)]:
        order=[j,h]
        a,b=z['sub'][order].astype(float)
        np.testing.assert_array_equal(a[0,:41],b[0,:41])
        u=z['target'][order,16:40].astype(float)
        np.testing.assert_array_equal(u[0,0],u[1,0])
        np.testing.assert_array_equal(z['ticks'][j],np.repeat(np.arange(363,387),5))
        left=(z['contacts'][order,:,:,0]==2).sum(-1)
        right=(z['contacts'][order,:,:,0]==3).sum(-1)
        for i in order:
            np.testing.assert_array_equal(z['sub'][i,::5,:21],z['q'][i,16:40])
        def first(m):
            x=np.flatnonzero(m)
            return int(x[0])*4 if len(x) else ''
        def times(m):
            return ' '.join(str(i*4) for i in np.flatnonzero(m))
        f,g=forces[j],forces[h]
        diff=np.max(abs(u[0]-u[1]),axis=1).repeat(5)
        summary.append(dict(tag=tag,rule=name,first_target_ms=first(diff>0),
            first_target_1mrad_ms=first(diff>=.001),first_left_count_ms=first(left[0]!=left[1]),
            first_left_1N_ms=first(abs(f['left_N']-g['left_N'])>=1),
            left_zero_a=times(f['left_N']==0),left_zero_b=times(g['left_N']==0),
            first_speed_ms=first(np.linalg.norm(a[:,24:27]-b[:,24:27],axis=1)>=.1),
            feet_flag_changes=int((z['feet'][j]!=z['feet'][h]).any(-1).sum())))
        for t in range(len(a)):
            row=dict(tag=tag,rule=name,k=363+t//5,ms=4*t,target_urad=diff[t]*1e6,
                knee_ctrl_urad=np.max(abs(a[t,[41,50]]-b[t,[41,50]]))*1e6,
                joint_urad=np.max(abs(a[t,7:21]-b[t,7:21]))*1e6,
                body_rate_gap=np.linalg.norm(a[t,24:27]-b[t,24:27]))
            for i,x in enumerate([f,g]):
                for key,value in dict(left_points=left[i,t],right_points=right[i,t],
                        left_N=x['left_N'][t],right_N=x['right_N'][t],left_mNm=x['left_Nm'][t]*1000,
                        right_mNm=x['right_Nm'][t]*1000,total_mNm=x['total_Nm'][t]*1000).items():
                    row[key+'_'+'ab'[i]]=value
            rows.append(row)
assert len(rows)==960
emit('repeats.csv',summary);emit('solve_pairs.csv',rows)
print('Verified 8 repeated pairs over 960 aligned 4ms solves per side')
