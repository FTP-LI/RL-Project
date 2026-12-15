"""Verify each displayed position on the solver clock and the media content hashes."""
from verify_rise_spin_steps import *
import struct
folder=out.parent/'rise-spin-order'
clip=json.loads((folder/'clip.json').read_bytes())
frames=[t for t in range(-120,101,4) for _ in range(10 if t in (-40,0,20,72) else 1)]
assert clip['fps']==12 and clip['frames']==frames
with (folder/'loss.csv').open() as f:cases=list(csv.DictReader(f))
assert [(c['schedule'],c['arm']) for c in cases]==[('ABBA','1-probe-a'),('ABBA','2-probe-a'),('BAAB','1-probe-b')]
with (folder/'aligned.csv').open() as f:table={(x['schedule'],x['arm'],int(x['rel_ms'])):x for x in csv.DictReader(f)}
for c in cases:
    src=folder.parent/'rise-spin-steps' if c['schedule']=='ABBA' else folder
    s=arrays(src/'677.npz',clip['sources'][c['schedule']])['sub'][order.index(c['arm'])].astype(float)
    for t in frames:
        u=int(c['index'])+t//4;row=table[c['schedule'],c['arm'],t]
        assert int(row['k'])==356+u//5 and int(row['sub'])==u%5+1
        np.testing.assert_allclose([float(row[x]) for x in ['left','right','vz','spin']],
               [s[u,83],s[u,84],s[u,23],components(s[u,:21],s[u,24:27])],rtol=0,atol=1e-8)
assert set(clip['images'])=={'contact.mp4','contact--40.png','contact-+0.png','contact-+20.png'}
for f,h in clip['images'].items():
    checked(folder/f,h)
    if f.endswith('.png'):assert struct.unpack('>II',(folder/f).read_bytes()[16:24])==(1200,576)
print('Verified three contact clocks and',len(frames),'frames with hashed media')
