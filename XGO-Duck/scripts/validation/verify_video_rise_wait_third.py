"""Reconcile the film index, column assignments and the measured frames."""
import hashlib,csv,json,struct
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-third'
meta=json.loads((out/'receipt.json').read_bytes())
info=json.loads((out/'clip.json').read_bytes())
assert info['sources']==meta['traces'] and info['fps']==12
for f,h in info['hashes'].items():
    file=out/f
    assert hashlib.sha256(file.read_bytes()).hexdigest()==h
    if f.endswith('.png'):assert struct.unpack('>II',file.read_bytes()[16:24])==(1280,240)
expected=[]
with (out/'motion.csv').open() as f:lookup={(r['tag'],r['arm'],int(r['k'])):int(r['wait']) for r in csv.DictReader(f)}
for k in [*range(352,431),*range(431,550,3),550]:
    for tag,snap in meta['snapshots'].items():
        if k<snap['clock']:continue
        arms=[meta['order'][j] for j in info['order'][tag]]
        assert [x[-1] for x in arms]==list('abab')
        assert [lookup[tag,arm,k] for arm in arms]==[4,4,3,3]
    expected.extend([k]*(12 if k in (352,354,355,401,402,550) else 1))
assert info['frames']==expected
print('Verified',len(expected),'frame indices, measured state sources and media checksums')
