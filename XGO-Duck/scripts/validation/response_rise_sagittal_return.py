"""Quantify what happened before the first edited command, then inspect the ensuing response."""
from screen_rise_sagittal_return import *
controls=rows(out/'commands.csv');motion=rows(out/'motion.csv')
roles=['selected-first','selected-repeat','phase-a','phase-b']
roster=[167,223,235,297,346,352,439,465,677,836]
by={(t['role'],int(t['world']),int(t['k'])):t for t in controls}
pose={(t['role'],int(t['world']),int(t['k'])):t for t in motion}
summary=[];deltas=[]
index={(r['role'],int(r['world'])):r for r in rows(out/'worlds.csv')}
m=read(out/'packet.json')
z=arrays(out/'poses.npz',m['pose_sha256'])
np.testing.assert_array_equal(z['worlds'],roster)
assert z['q'].shape==(4,101,10,21)
for i,role in enumerate(roles):
    for j,w in enumerate(roster):
        entries=[by[role,w,k] for k in range(330,431)]
        event=next((int(x['k']) for x in entries if int(x['risk'])),'')
        changes=[int(x['k']) for x in entries if abs(float(x['normal'])-float(x['received']))>2e-5]
        seq=z['q'][i,:,j].astype(float)
        assert np.max(abs(seq[:,20]-[float(x['angle']) for x in entries]))<1e-6
        col=lambda key:np.array([float(t[key]) for t in entries])
        sent=col('received');prior_cmd=col('previous')
        np.testing.assert_allclose(sent[:-1],prior_cmd[1:],atol=2e-5,rtol=0)
        assert np.max(abs(sent-prior_cmd))<=.04003
        assert not changes or (min(changes)>=event and max(changes)<event+5)
        t=changes[0] if changes else event
        row=index[role,w];flag=m['stable'][role][str(w)]
        assert int(row['terminal'])==int(flag==150)
        summary.append(dict(role=role,world=w,entry=row['entry'],warning=event,changed=len(changes),
            first=changes[0] if changes else '',last=changes[-1] if changes else '',
            withheld_rad=sum(float(by[role,w,k]['normal'])-float(by[role,w,k]['received']) for k in changes),
            stable=flag,timely=row['timely'],roll=row['roll'],complete=row['complete']))
        if not t:continue
        for dt in (-5,-1,0,1,2,5,10):
            k=t+dt;n=k-330;r=entries[n]
            if (role,w,k) not in pose:continue
            delta=max(abs(seq[n]-z['q'][0,n,j]))
            ph=pose[role,w,k]
            assert abs(float(ph['tilt_deg'])-np.degrees(np.arccos(np.clip(1-2*seq[n,4:6].dot(seq[n,4:6]),-1,1))))<.002
            deltas.append(dict(role=role,world=w,anchor=t,k=k,ms=20*dt,pitch=r['pitch'],side=r['side'],
              actual_tilt=ph['tilt_deg'],actual_speed=ph['speed_rad_s'],right_load=r['right'],left_load=r['left'],
              actual_ankle=r['angle'],normal=r['normal'],sent=r['received'],ankle_change=float(r['angle'])-float(entries[t-330]['angle']),
              qpos_gap_first=delta))
common.emit('differences',deltas);common.emit('response',summary)
with np.load(out/'conditions.npz') as f:
    for t in summary:assert t['stable']==(f['flags'][roles.index(t['role']),-150:,t['world']]==0).sum()
print('Verified',len(summary),'controller paths and',sum(t['changed'] for t in summary),'edited commands')
