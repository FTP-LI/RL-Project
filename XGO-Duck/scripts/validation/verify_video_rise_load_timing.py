"""Reconcile the film index, column assignments and the measured frames."""
import hashlib,csv,json,struct
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-load-timing'
meta=json.loads((out/'receipt.json').read_bytes())
holds={401,550}|{a['entry'] for a in meta['arms'].values() if a['entry'] and a['wait']==3}|{v['clock'] for v in meta['snapshots'].values()}
info=json.loads((out/'clip.json').read_bytes())
assert info['sources']==meta['traces'] and info['fps']==12
for f,h in info['hashes'].items():
    file=out/f
    assert hashlib.sha256(file.read_bytes()).hexdigest()==h
    if f.endswith('.png'):assert struct.unpack('>II',file.read_bytes()[16:24])==(1280,1200)
expected=[]
with (out/'motion.csv').open() as f:lookup={(r['tag'],r['arm'],int(r['k'])):int(r['age']) for r in csv.DictReader(f)}
for k in [*range(175,300,4),*range(300,431),*range(431,550,2),550]:
    for tag,snap in meta['snapshots'].items():
        if k<snap['clock']:continue
        arms=[snap['order'][j] for j in info['order'][tag]]
        assert [x[-1] for x in arms]==list('abab') and arms==['original-a','original-b','alternate-a','alternate-b']
        assert [lookup[tag,arm,k] for arm in arms]==[k-snap['clock']]*4
    expected.extend([k]*(9 if k in holds else 1))
assert info['frames']==expected
print('Verified',len(expected),'frame indices, measured state sources and media checksums')
