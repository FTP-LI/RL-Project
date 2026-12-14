"""Extract the exact control inputs and history overrides. No hardware connection."""
from review_standing_transfer_repeatability import ROOT,read,verified,motor
import numpy as np
out=ROOT/'records/reports/stand-package-feedback'
spec=read(ROOT/'configs/experiments/stand_package_feedback.json')
node=read(ROOT/'project.json')['goal_execution'][spec['source'].replace('-','_')]
c=read(verified(ROOT/node['protocol'],node['protocol_sha256']))
src=verified(ROOT/node['collection'],node['collection_sha256'])
home=np.asarray(c['policy_home']['stand-and-base'],np.float32)
base=np.asarray(c['environment']['model_home'],np.float32)
names=c['walking']['joint_names']
assert names[11]=='right_hip_pitch' and names[3]== 'left_knee' and names[12]=='right_knee'
cases=[]
for role,meta in read(src)['branches'].items():
    folder=src.parent/role
    sent,obs=motor(folder,meta)
    logs=read(verified(folder/'pivot-journal/dwell-events.json',meta['dwell-events.json']))
    support=read(verified(folder/'pivot-journal/support.json',meta['support.json']))
    for label,seq in support['traces'].items():
        w=int(label)
        entry=next((a['control'] for a in logs[label] if a['entry']),None)
        if entry is None:continue
        records=[r for r in seq if entry<=r['k']<entry+51]
        assert len(records)==51 and all(r['active'] for r in records)
        j=entry-100
        x=obs[j:j+51,w].copy()
        x[:,6:20]+=base-home
        x[:,34:]=0.
        prev=sent[j-1:j+50,w]
        cmd=sent[j:j+51,w]
        for key,ref in [('previous',prev),('sent',cmd)]:
            np.testing.assert_allclose(np.array([r[key] for r in records]),ref,atol=2e-5,rtol=0)
        y=np.asarray([r['history'] for r in records],np.float32)
        swaps={a['control'] for a in logs[label] if a['knees']}
        hip={a['control']:a['hip_rad'] for a in logs[label] if a['hip_rad']}
        override=[r['k'] in swaps for r in records]
        correction=[hip.get(r['k'],0.) for r in records]
        cases.append((role,w,entry,x,y,prev,cmd,override,correction))
assert len(cases)==24
np.savez_compressed(out/'samples.npz',home=home,limits=np.asarray(c['environment']['joint_limits'],np.float32),names=names,
    **dict(zip(['role','world','entry','x','raw','prev','cmd','knees','hip'],map(np.stack,zip(*cases)))))
print('extracted',len(cases))
