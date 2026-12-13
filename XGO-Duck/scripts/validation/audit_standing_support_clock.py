"""Audit the two read paths and count disagreements separately from motor delivery."""
from review_standing_transfer_repeatability import source,verified,window,motor,read,table,ROOT
import numpy as np
import json
OUT=ROOT/'records/reports/standing-support-clock'
def main():
    d,c,cfg,proof=source(OUT.name)
    sample={};rows=[];counts=[];packets=[];gaps=[]
    assert c['actor_weights_unchanged'] and not c['hardware_io']
    for role,b in c['branches'].items():
        assert c["early_restore"][role]==dict(physical=proof["proof"],planner=proof["memory"])
        folder=d/role
        with np.load(verified(folder/'support-clock.npz',b['timing_sha256'])) as obj:z=dict(obj)
        f=window(folder,b,331,413)
        sent,_=motor(folder,b)
        def found(key):return z[key][:,:,[0,4]]>0
        before=found('before_sensor')[:-1]
        after=found('after_sensor')[:-1]
        feet=z['found'][1:]
        assert feet.shape==(83,896,2)
        np.testing.assert_array_equal(feet,f['original_feet'])
        np.testing.assert_array_equal(feet,before)
        np.testing.assert_array_equal(feet,found("solve_sensor")[4:-5:5])
        np.testing.assert_array_equal(after,found("decision_sensor")[1:])
        pre=z['before_loads'][:-1,:,1:]
        post=z['after_loads'][:-1,:,1:]
        np.testing.assert_allclose(pre,z['solve_loads'][4:-5:5,:,1:],rtol=0,atol=2e-5)
        np.testing.assert_allclose(post,z['read'][1:,:,1:],rtol=0,atol=2e-5)
        np.testing.assert_allclose(post,z['decision_loads'][1:,:,1:],rtol=0,atol=2e-5)
        ids=proof['worlds']
        sample[role+'_ids']=ids
        sample[role+'_before']=pre[:,ids]
        sample[role+'_after']=post[:,ids]
        sample[role+'_contact']=feet[:,ids]
        sample[role+'_refreshed']=after[:,ids]
        for name,a in [('all',np.arange(896)),('planned',np.array(proof['worlds']))]:
            ix=np.s_[:,a,:]
            counts.append(dict(role=role,group=name,foot_samples=int(feet[ix].size),
                flags_different=int((before[ix]!=after[ix]).sum()),
                marked_off_load_ge_010=int((~feet[ix]&(post[ix]>=.1)).sum()),
                marked_on_load_lt_0001=int((feet[ix]&(post[ix]<.0001)).sum()),
                marked_off_solved_ge_010=int((~feet[ix]&(pre[ix]>=.1)).sum()),
                dual_threshold_changed=int(((pre[ix]>=.1).all(-1)!=(post[ix]>=.1).all(-1)).sum())))
        for i,w,j in zip(*np.nonzero(before!=after)):
            gaps.append(dict(role=role,world=w,k=i+331,side=['left','right'][j],found=int(feet[i,w,j]),before=pre[i,w,j],after=post[i,w,j],after_found=int(after[i,w,j])))
        events=read(verified(folder/'pivot-journal/dwell-events.json',b['dwell-events.json']))
        for w in map(int,z['focus']):
            entry=next((r['control'] for r in events[str(w)] if r['entry']),-1)
            logs={x['control']:x for x in events[str(w)] if 'delivered' in x}
            for i,k in enumerate(range(331,414)):
                j=k-100
                v=f['qvel'][i,w]
                row=dict(role=role,world=w,k=k,entry=entry,left=int(before[i,w,0]),right=int(before[i,w,1]),
                     left_pre=pre[i,w,0],right_pre=pre[i,w,1],left_post=post[i,w,0],right_post=post[i,w,1],
                     left_after=int(after[i,w,0]),right_after=int(after[i,w,1]),
                     pitch_rate=v[4],yaw_rate=v[5],right_target=sent[j,w,13],
                     right_change=sent[j,w,13]-sent[j-1,w,13],right_angle=f['qpos'][i,w,c['qpos_joint_addresses'][13]],
                     right_speed=v[c['qpos_joint_addresses'][13]-1],eligible=int(k in logs))
                rows.append(row)
                if k in logs:
                    event=logs[k]
                    np.testing.assert_allclose(event['feet'],post[i,w],atol=2e-5)
                    diff=np.array(event['delivered'])-event['original']
                    packets.append(dict(role=role,world=w,k=k,left_delta=diff[0],right_delta=diff[1],
                        right_change=row['right_change'],yaw_rate=v[5]))
    np.savez_compressed(OUT/'planned.npz',**sample)
    for role in c['branches']:
        fields=[{'role':role,'world':w,'k':i+331,'left_pre':l,'right_pre':r,'left_post':a,'right_post':b}
            for i,(x,y) in enumerate(zip(sample[role+'_before'],sample[role+'_after'])) for w,(l,r),(a,b) in zip(sample[role+'_ids'],x,y)
            if (min(l,r)>=np.float32(.10))!=(min(a,b)>=np.float32(.10))]
        table(OUT/(role+'-threshold.csv'),fields)
    table(OUT/'timing.csv',rows);table(OUT/'population.csv',counts)
    table(OUT/'mismatch.csv',gaps);table(OUT/'brake.csv',packets)
    print(*[x for x in counts if x['group']=='planned'],sep='\n')
    print('PASS',len(gaps),'different contact flags',len(packets),'ankle packets')
if __name__=='__main__':main()
