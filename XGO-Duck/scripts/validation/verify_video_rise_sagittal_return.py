"""Check the full time base, edit markers, physical angles and pause frames for all displayed worlds."""
from screen_rise_sagittal_return import *
import struct
m=read(out/'film.json')
assert m['fps']==12 and m['model']==read(root/'configs/experiments/rise_second_spin.json')['model_hash']
assert m['source']==read(out/'packet.json')['pose_sha256']
poses=arrays(out/'poses.npz',m['source'])
order=['selected-first','selected-repeat','phase-a','phase-b']
assert m['order']==order
data={(t['role'],int(t['world']),int(t['k'])):t for t in rows(out/'commands.csv')}
ref={(t['role'],int(t['world']),int(t['k'])):t for t in rows(out/'motion.csv')}
changed={(role,w,k) for (role,w,k),r in data.items() if abs(float(r['received'])-float(r['normal']))>2e-5}
subjects=[297,439,677]+sorted({w for role,w,k in changed}-{297,439,677})
subjects.extend([465,167])
frames=[];files=['matched.mp4'];n=0
for i in range(0,len(subjects),3):
    ws=subjects[i:i+3]
    steps={k for role,w,k in changed if w in ws}
    t=min(steps,default=395)
    for k in range(min(t-10,365),416):
        for j,role in enumerate(order):
            for w in ws:
                q=poses['q'][j,k-330,poses['worlds'].tolist().index(w)].astype(float)
                point=data[role,w,k]
                assert abs(q[-1]-float(point['angle']))<1e-6
                if (role,w,k) in ref:
                    a=np.degrees(np.arccos(np.clip(1-2*q[4:6].dot(q[4:6]),-1,1)))
                    assert abs(a-float(ref[role,w,k]['tilt_deg']))<.002
                n+=1
        if k in (t,395,401):files.append(f'group-{i//3+1}-step-{k}.png')
        frames.extend([[ws,k]]*(20 if k in (t,395,401) else 5 if k in steps else 2))
assert frames==m['frames'] and set(files)==set(m['images'])
for name,h in m['images'].items():
    checked(out/name,h)
    if name.endswith('.png'):assert struct.unpack('>II',(out/name).read_bytes()[16:24])==(1280,896)
print('Verified',len(frames),'frames and',n,'panel states in',len(files),'files')
