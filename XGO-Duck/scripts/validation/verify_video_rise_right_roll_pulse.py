"""Check recorded animation inputs, solver offsets, output hash and still images."""
import hashlib,json,numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-right-roll-pulse'
clip=json.loads((out/'clip.json').read_bytes())
assert clip['indices']==[*range(0,60,2),*range(60,165,5)] and clip['fps']==8
assert clip['worlds']==[439] and clip['trials']==['first','second']
assert hashlib.sha256((out/'right-hip.mp4').read_bytes()).hexdigest()==clip['sha256']
for loc in clip['trials']:
    for role in 'ABC':
        with np.load(out/(loc+'-'+role+'-ground.npz')) as f:
            j=f['worlds'].tolist().index(439)
            q=f['q'][clip['indices'],j];v=f['v'][clip['indices'],j]
            assert np.isfinite(q).all() and np.isfinite(v).all() and len(q)==51
            assert abs((q[:,3:7]**2).sum(-1)-1).max()<1e-4
for k in [391,401,411,423]:
    assert 5*(k-391) in clip['indices']
    p=(out/f'step-{k}.png').read_bytes()
    assert p[:8]==b'\x89PNG\r\n\x1a\n' and int.from_bytes(p[16:20],'big')==1008 and int.from_bytes(p[20:24],'big')==560
print('Checked rendered clip digest, 4 stills, 306 poses and timing.')
