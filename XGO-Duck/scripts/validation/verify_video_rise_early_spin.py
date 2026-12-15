"""Verify the three clocks and match every pose to the published full-batch replay."""
from analyze_rise_early_spin import *
import struct
m=read(out/'film.json');z=arrays(out/'batch.npz',m['source'])
assert m['fps']==12 and m['model']==read(root/'configs/experiments/rise_second_spin.json')['model_hash']
order=read(out/'sources.json')['order']
events={(r['role'],int(r['world'])):r for r in rows(out/'alerts.csv')}
assert m['order']==[['phase-b',297],['phase-a',439],['phase-b',439],['phase-a',677],['phase-b',677],['phase-b',167]]
points={(r['role'],int(r['world']),int(r['k'])):r for r in rows(out/'alignment.csv')}
with np.load(batch/'poses.npz') as p:poses=dict(p)
motion={(r['role'],int(r['world']),int(r['k'])):r for r in rows(batch/'motion.csv')}
frames=[]
for name,start,end in [('second',-7,7),('age',20,44),('step',386,405)]:
    for n in range(start,end+1):
        times=[]
        for role,w in m['order']:
            e=events[role,w];k=n+{'second':int(e['second']),'age':int(e['entry']),'step':0}[name]
            point=points[role,w,k];times.append(k)
            assert int(point['trigger'])==int(str(k)==e['hit'])
            i=order.index(role);j=z['worlds'][i].tolist().index(w)
            x=z['qpos'][i,k-330,j].astype(float);ref=motion[role,w,k]
            angle=np.degrees(np.arccos(np.clip(1-2*x[4:6].dot(x[4:6]),-1,1)))
            assert abs(angle-float(ref['tilt_deg']))<.005 and abs(x[2]*1000-float(ref['height_mm']))<.001
            if w==167:continue
            q=poses['q'][poses['roles'].tolist().index(role),poses['controls'].tolist().index(k),poses['worlds'].tolist().index(w)]
            np.testing.assert_array_equal(q,z['qpos'][i,k-330,j])
        length=18 if (name,n) in [('second',0),('age',40),('step',395),('step',401)] else 5 if n in (start,end) else 2
        frames.extend([[name,n,times]]*length)
assert m['frames']==frames and len(frames)==202 and len(m['images'])==5
for name,h in m['images'].items():
    checked(out/name,h)
    if name.endswith('.png'):assert struct.unpack('>II',(out/name).read_bytes()[16:24])==(1200,704)
print('Verified 202 video frames and 360 pose references on three clocks')
