"""Inspect only measurements available before the first physical yaw intervention."""
from review_standing_transfer_repeatability import source,verified,window,motor,read,table,ROOT
import numpy as np
OUT=ROOT/'records/reports/rise-before-yaw'
def main():
    d,c,cfg,saved=source("standing-left-yaw")
    old,meta,_,_=source('online-handoff-snapshot')
    prefix=window(old/'selected-first',meta['branches']['selected-first'],330,330)
    raw=[];samples={};angles=[]
    for role,b in c['branches'].items():
        assert c['early_restore'][role]==dict(physical=saved['proof'],planner=saved['memory'])
        folder=d/role
        seq=window(folder,b,331,377)
        t={k:np.concatenate((prefix[k],v)) for k,v in seq.items()}
        targets,inputs=motor(folder,b)
        endpoint=dict(np.load(verified(folder/'endpoint-contact.npz',b['contact_sha256'])))
        # The current branch's endpoint row 330 was sampled before restoration.
        # Replace only this row with the source endpoint attached to the verified saved state.
        source_branch=meta['branches']['selected-first']
        with np.load(verified(old/'selected-first/endpoint-contact.npz',source_branch['contact_sha256'])) as original:
            for field in ['fresh','cached','constraint_points']:
                endpoint[field][330]=original[field][330]
        np.testing.assert_array_equal(endpoint['control'][330:378],t['control'])
        np.testing.assert_array_equal(endpoint['fresh'][330:378,:,1],t['head_contact'])
        np.testing.assert_array_equal(endpoint['cached'][330:378,:,1],t['head_contact'])
        np.testing.assert_array_equal(endpoint['constraint_points'][330:378,:,1]>0,t['head_contact'])
        logs=read(verified(folder/'pivot-journal/dwell-events.json',b['dwell-events.json']))
        assert not any('delivered' in x and x['control']<377 for log in logs.values() for x in log)
        for w in saved['worlds']:
            log=logs[str(w)]
            entry=next((x['control'] for x in log if x['entry']),None)
            for j,k in enumerate(range(330,378)):
                x=inputs[k-100,w]
                angle=float(np.degrees(np.arccos(np.clip(-x[5]/np.linalg.norm(x[3:6]),-1,1))))
                held=int(any('held' in ev and ev['control']==k for ev in log))
                keys=dict(qpos=t['qpos'][j,w],joints=t['qpos'][j,w,7:],qvel=t['qvel'][j,w],feet=t['original_feet'][j,w].astype(int),
                    body=t['angular_velocity'][j,w],gravity=x[3:6],obs=x[:34],target=targets[k-100,w])
                data=dict(arm=role,world=w,k=k,entry=entry,left=int(keys['feet'][0]),right=int(keys['feet'][1]),
                    points=int(endpoint["constraint_points"][k,w,1]),head=int(t['head_contact'][j,w]),height=t['height'][j,w],tilt=angle,gyro=np.linalg.norm(x[:3]),held=held,
                    neck=keys['target'][5],yaw=keys['body'][2])
                for name,v in keys.items():
                    a=samples.setdefault((w,k,name),v)
                    data[name+'_diff']=np.max(np.abs(v-a))
                raw.append(data)
                if w in (439,672):angles.append(data)
    table(OUT/'pairs.csv',angles)
    table(OUT/'planned.csv',raw)
    print('verified',len(raw))
if __name__=='__main__':main()
