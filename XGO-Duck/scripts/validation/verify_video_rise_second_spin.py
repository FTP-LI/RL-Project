"""Verify the two clocks, case titles, actual samples, and media hashes."""
from screen_rise_second_spin import *
import struct
m=read(out/'film.json')
def rows(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
entries={(r['schedule'],r['arm']):r for r in rows('cases') if r['second']}
assert len(entries)==5 and set(entries)==set(map(tuple,m['order']))
ids=[f'{i}-{s}' for i in (1,2) for s in cfg['order']]
for key,title in zip(m['order'],m['labels'],strict=True):
    variant,role=key
    f={'ABAB':out,'ABBA':out.parent/'rise-spin-steps','BAAB':out.parent/'rise-spin-order'}[variant]
    s=arrays(f/'677.npz',m['sources'][variant])
    c=entries[variant,role];j=ids.index(role);t=int(c['second'])-356
    for n in range(-100,217,4):
        i=5*t+n//4
        assert 0<=i<len(s['sub'][j])
        if not i%5:np.testing.assert_array_equal(s['sub'][j,i,:21],s['q'][j,i//5])
    gap=s['obs'][j,t,9].item()+home[3]-s['prev'][j,t,3].item()
    assert abs(gap-float(c['gap']))<1e-7
    _,duration,kind=loss(s['sub'][j,:,83])
    assert c['kind']==kind
    assert (title.endswith(str(duration)+'ms') if duration else title.endswith('未卸力'))
    assert ('长中断' in title)==(kind=='long') and ('新重放' in title)==(variant=='ABAB')
p=arrays(out.parent/'rise-knee-batch'/'poses.npz',m['sources']['batch'])
points={(r['role'],int(r['world']),int(r['k'])):r for r in rows('before')}
for k in range(350,411):
    for name in ['phase-a','phase-b']:
        for w in (297,439,677):
            record=points[name,w,k]
            q=p['q'][p['roles'].tolist().index(name),p['controls'].tolist().index(k),p['worlds'].tolist().index(w)].astype(float)
            angle=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
            assert abs(angle-float(record['tilt']))<.002,(name,w,k,angle,record['tilt'])
assert m['frames']==[[tag,n] for tag,times in [('local',range(-100,217,4)),('batch',range(350,411))]
                      for n in times for _ in range(13 if n in (-100,0,152,204,350,380,393,401,402) else 1)]
assert m['fps']==12 and len(m['images'])==5
for name,h in m['images'].items():
    checked(out/name,h)
    if name.endswith('.png'):assert struct.unpack('>II',(out/name).read_bytes()[16:24])==(1200,704)
print('Verified',len(m['frames']),'frames, 5 event labels and 366 full-batch poses')
