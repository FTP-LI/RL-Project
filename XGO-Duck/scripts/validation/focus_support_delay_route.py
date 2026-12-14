"""Export an aligned screen vs. two online routes. Use the real stored prefix before the k175 restore."""
from review_standing_transfer_repeatability import ROOT,read,verified,window,table
from pathlib import Path
import numpy as np,csv
stage='support-delay-route'
out=ROOT/'records/reports'/stage
screen=out.parent/'rise-support-delay'
worlds=[677,439,297,346]
roles=['screen','selected-first','selected-repeat']
def csvrows(p):
    with p.open() as f:return list(csv.DictReader(f))
log=read(ROOT/'project.json')['goal_execution']
node=log['support_delay_route']
meta=read(verified(ROOT/node['collection'],node['collection_sha256']))
raw=(ROOT/node['collection']).parent
columns=['role','world','k','tilt_deg','speed_rad_s','left_fresh','right_fresh','head_fresh','stable']
motion=[];paths=[];starts=[];packets=[];poses=[]
timing=csvrows(out/'entry_check.csv')
scores=csvrows(out/'worlds.csv')
for i,role in enumerate(roles):
    if not i:
        folder=raw.parent/screen.name/'support-delay'
        # The other file's 101--175 portion is the pre-restore computation, not the physical prefix.
        with np.load(screen/'excerpt.npz') as s,np.load(screen/'watch-excerpt.npz') as u:
            q=np.stack([z['qpos'][2,:,list(z['worlds']).index(w)] for z in [s,u] for w in worlds if w in z['worlds']],axis=1)
            np.testing.assert_array_equal(s['worlds'],[439,677,297])
            assert 346 in u['worlds']
        rows=[x for x in csvrows(screen/'motion.csv') if x['role']=='support-delay' and int(x['world']) in worlds]
        for x in rows:motion.append({k:(role if k=='role' else v) for k,v in x.items() if k in columns})
        loads=[x for x in csvrows(screen/'loads.csv') if x['role']=='support-delay']
        ev=[dict(world=x['world'],first=x['eligible'],entry=x['entry'],delay=x['minimum_delay'],minimum=x['minimum']) for x in csvrows(screen/'outcomes.csv') if x['role']=='support-delay']
        sc=[x for x in csvrows(screen/'worlds.csv') if x['role']=='support-delay']
    else:
        b=meta['branches'][role];folder=raw/role
        a=window(folder,b,101,600)
        q=a['qpos'][:,worlds]
        with np.load(verified(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:
            fresh=z['fresh']
        for j,w in enumerate(worlds):
            ang=np.degrees(np.arccos(np.clip(1-2*(q[:,j,4:6].astype(float)**2).sum(1),-1,1)))
            omega=np.linalg.norm(a['angular_velocity'][:,w],axis=1)
            ok=(ang<=15)&(omega<=1)&(abs(a['height'][:,w]-.139158)<=.02)&a['original_feet'][:,w].all(1)&a['active'][:,w]&a['joint_envelope_ok'][:,w]
            for k in range(176,551):
                z=k-101
                motion.append(dict(role=role,world=w,k=k,tilt_deg=ang[z],speed_rad_s=omega[z],left_fresh=int(fresh[k,w,2]),right_fresh=int(fresh[k,w,3]),head_fresh=int(fresh[k,w,1]),stable=int(ok[z])))
        loads=[x for x in csvrows(out/'loads.csv') if x['role']==role]
        ev=[x for x in timing if x['role']==role]
        sc=[x for x in scores if x['role']==role]
    poses.append(q)
    for j,w in enumerate(worlds):
        rec=next((x for x in ev if int(x['world'])==w),{})
        score,=[x for x in sc if int(x['world'])==w]
        p=folder/'pivot-journal'/f'measured-path-{w}.npz'
        plan=None
        if p.exists():
            with np.load(p) as z:plan=z['planned_qpos']
            np.testing.assert_allclose(plan[0],q[74,j],atol=1e-7,rtol=0)
            for k,vec in enumerate(plan):paths.append(dict(role=role,world=w,index=k,**{f'j{l+1}':v for l,v in enumerate(vec[7:])}))
        entry=rec.get('entry','');first=rec.get('first','')
        watch=[x for x in motion if int(x['world'])==w and x['role']==role and 401<=int(x['k'])<=550]
        assert len(watch)==150
        starts.append(dict(role=role,world=w,actual=score['actual'],path=int(plan is not None),eligible=first,minimum=rec.get('minimum',''),delay=rec.get('delay',''),entry=entry,
             wait=int(entry)-int(first) if entry else '',stable=sum(int(x['stable']) for x in watch),roll=score['roll'] if i==0 else score['roll_entry']))
        for x in loads:
            if int(x['world'])==w:
                packets.append(dict(role=role,**{k:x[k] for k in ['world','k','left_bw','right_bw','head_contact','ready','active','hip_target','hip_position','body_speed']}))
table(out/'motion.csv',motion);table(out/'switch.csv',starts);table(out/'plans.csv',paths);table(out/'inputs.csv',packets)
np.savez_compressed(out/'excerpt.npz',qpos=np.stack(poses),control=np.arange(101,601),roles=roles,worlds=worlds)
for row in starts:print(*row.values())
