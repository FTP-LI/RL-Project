"""Cross-check playback times against the state index and the archived video hash."""
from pathlib import Path
import hashlib,json,struct,csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-gyro-fork'
meta=json.loads((out/'receipt.json').read_bytes())
info=json.loads((out/'clip.json').read_bytes())
assert hashlib.sha256((out/'states.npz').read_bytes()).hexdigest()==info['source']==meta['packet_hash']
for f,h in info['hashes'].items():
    file=out/f
    assert hashlib.sha256(file.read_bytes()).hexdigest()==h
    if f.endswith('.png'):assert struct.unpack('>II',file.read_bytes()[16:24])==(1280,912)
assert info['fps']==20
expected=[]
with (out/'motion.csv').open() as f:lookup={(int(r['world']),r['role'],int(r['k'])) for r in csv.DictReader(f)}
for k in range(353,551):
    for w in (677,346,352):
        for arm in meta['order']:assert (w,arm,k) in lookup
    expected.extend([k]*(10 if k in (353,376,378,401,550) else 3 if k<=400 else 1))
assert expected==info['frames']
print('Verified synchronized handoff video and',len(expected),'frame indices')
