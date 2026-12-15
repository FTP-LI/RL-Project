"""Check the full time base, edit markers, physical angles and pause frames for all displayed worlds."""
from extract_rise_before_unload import *
import struct

history=read(out/'film.json');z=dataset()
assert history['order']==[8,32,33] and history['fps']==12
assert history['model']==read(root/'configs/experiments/rise_second_spin.json')['model_hash']
assert history['source']==sha(out/'sources.npz')
data={(r['path'],int(r['k'])):r for r in rows(out/'aligned.csv')}
files=['matched.mp4'];frames=[]
for mode,seq,hold in [('age',range(45),[11,21,31]),('step',range(380,401),[385,390,392,394])]:
    for t in seq:
        frames.extend([[mode,t]]*(22 if t in hold else 3))
        if t in hold:files.append(f'{mode}-{t}.png')
        for i,path in zip([8,32,33],['reference','A','B']):
            k=t if mode=='step' else t+int(z['entry'][i,8])
            r=data[path,k];q=z['qpos'][i,k-342,8]
            np.testing.assert_allclose([q[9],q[11],*z['loads'][i,k-342,8,1:]],
                [float(r[key]) for key in ('left_hip_pitch_angle','left_ankle_angle','left','right')],atol=2e-6)
assert frames==history['frames'] and set(files)==set(history['images'])
for name,h in history['images'].items():
    checked(out/name,h)
    if name.endswith('.png'):assert struct.unpack('>II',(out/name).read_bytes()[16:24])==(1200,608)
print('Verified history',len(frames),'frames')
if '--history' in sys.argv:sys.exit()
m=read(out/'trial-film.json')
assert m['fps']==12 and m['model']==read(root/'configs/experiments/rise_second_spin.json')['model_hash']
assert m['source']==read(out/'packet.json')['pose_sha256']
poses=arrays(out/'poses.npz',m['source'])
order=['selected-first','selected-repeat','phase-a','phase-b']
assert m['order']==order
data={(t['role'],int(t['world']),int(t['k'])):t for t in rows(out/'commands.csv')}
ref={(t['role'],int(t['world']),int(t['k'])):t for t in rows(out/'motion.csv')}
changed={(role,w,k) for (role,w,k),r in data.items() if abs(float(r['received'])-float(r['normal']))>2e-5}
subjects=[297,439,677]+sorted({w for role,w,k in changed}-{297,439,677})
while len(subjects)%3:subjects.append(next(w for w in poses['worlds'].tolist() if w not in subjects))
frames=[];files=['trial.mp4'];n=0
for i in range(0,len(subjects),3):
    ws=subjects[i:i+3]
    steps={k for role,w,k in changed if w in ws}
    t=min(steps,default=395)
    for k in range(min(t-10,365),416):
        for j,role in enumerate(order):
            for w in ws:
                q=poses['q'][j,k-330,poses['worlds'].tolist().index(w)].astype(float)
                point=data[role,w,k]
                assert abs(q[9]-float(point['angle']))<1e-6
                if (role,w,k) in ref:
                    a=np.degrees(np.arccos(np.clip(1-2*q[4:6].dot(q[4:6]),-1,1)))
                    assert abs(a-float(ref[role,w,k]['tilt_deg']))<.002
                n+=1
        if k in {t,395,401,*steps}:files.append(f'group-{i//3+1}-step-{k}.png')
        frames.extend([[ws,k]]*(20 if k in {t,395,401,*steps} else 5 if k in steps else 2))
assert frames==m['frames'] and set(files)==set(m['images'])
for name,h in m['images'].items():
    checked(out/name,h)
    if name.endswith('.png'):assert struct.unpack('>II',(out/name).read_bytes()[16:24])==(1280,896)
print('Verified',len(frames),'frames and',n,'panel states in',len(files),'files')
