"""Cross-check playback times against the state index and the archived video hash."""
from pathlib import Path
import hashlib,json,struct,csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-switch-response'
meta=json.loads((out/'receipt.json').read_bytes())
info=json.loads((out/'clip.json').read_bytes())
assert hashlib.sha256((out/'states.npz').read_bytes()).hexdigest()==info['source']==meta['packet_hash']
for f,h in info['hashes'].items():
    file=out/f
    assert hashlib.sha256(file.read_bytes()).hexdigest()==h
    if f.endswith('.png'):assert struct.unpack('>II',file.read_bytes()[16:24])==(1056,1120)
assert info['fps']==20
expected=[]
with (out/'motion.csv').open() as f:lookup={(int(r['world']),r['role'],int(r['k'])) for r in csv.DictReader(f)}
for k in range(353,551):
    for w in (677,346):
        for arm in meta['order']:assert (w,arm,k) in lookup
    for p in range(5 if 353<=k<=365 or 401<=k<=411 else 1):
        expected.extend([[k,p]]*(8 if p==0 and k in (353,362,401,407,550) else 1))
assert hashlib.sha256((out/'substeps.npz').read_bytes()).hexdigest()==info['substeps']==meta['substeps_hash']
assert expected==info['frames']
print('Verified synchronized handoff video and',len(expected),'frame indices')
