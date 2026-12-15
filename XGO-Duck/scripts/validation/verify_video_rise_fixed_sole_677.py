"""Check time, poses, force labels and frame provenance for both video sections."""
from audit_rise_fixed_sole_677 import out,read,sha,load,np
import csv,struct
meta=read(out/'clip.json')
assert meta['fps']==12
expected=[];seen={}
for phase,first in [('pulse',363),('exact',365)]:
    info=read(out/(phase+'.json'))
    offset=20*(first-363)
    with (out/(phase+'-motion.csv')).open() as f:rows={(x['tag'],x['arm'],int(x['ms'])):x for x in csv.DictReader(f)}
    for t in ('run1a','run1b'):
        key=phase+'-'+t+'.npz';z=load(out/key,info['traces'][t])
        seen[key]=info['traces'][t]
        for col,j in enumerate([0,3,1,2]):
            role=info['order'][j]
            assert role==['base1','base2','change1','change2'][col]
            for ms in range(offset,160,4):
                i=(ms-offset)//4
                assert z['ticks'][j,i]==363+ms//20
                row=rows[t,role,ms]
                np.testing.assert_allclose([float(row['left_N']),float(row['right_N'])],
                    z['load_newton'][j,i,2:4],atol=2e-6,rtol=0)
                assert np.isfinite(z['sub'][j,i,:21]).all()
    for ms in range(offset,160,4):expected.extend([[first,ms]]*(12 if ms in (40,68,156) else 3))
assert expected==meta['frames'] and seen==meta['sources']
for name,h in meta['hashes'].items():
    f=out/name;assert sha(f)==h
    if name.endswith('.png'):assert struct.unpack('>II',f.read_bytes()[16:24])==(1280,768)
print('Verified',len(expected),'paired video frames and 560 per-panel labels')
