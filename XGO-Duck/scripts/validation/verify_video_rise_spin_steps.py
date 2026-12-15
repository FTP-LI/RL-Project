"""Check each displayed frame against the solver and feedback clocks."""
from verify_rise_spin_steps import *
import struct
info=json.loads((out/'clip.json').read_bytes())
assert info['trace']==m['trace'] and info['indices']==[1,2,5,6] and info['fps']==20
indices=[]
for i in range(970):
    k=356+i//5
    if i<350:
        if not (363<=k<=371 or 390<=k<=402 or i%5==4):continue
        if i%5==4:
            np.testing.assert_array_equal(z['sub'][:,i,41:62],z['q'][:,k+1-356])
            np.testing.assert_array_equal(z['sub'][:,i,62:82],z['v'][:,k+1-356])
    elif i%10!=9:continue
    else:assert k+1 in range(428,551,2)
    indices.extend([i]*(14 if i in (40,51,54,59,224,229,969) else 1))
assert indices==info['frames']
assert set(info['images'])=={'solves.mp4','solve-041.png','solve-052.png','solve-225.png','solve-970.png'}
for f,h in info['images'].items():
    checked(out/f,h)
    if f.endswith('.png'):assert struct.unpack('>II',(out/f).read_bytes()[16:24])==(1024,768)
print('Verified',len(indices),'frames and four stills with the score boundary at solve 225')
