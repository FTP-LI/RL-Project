"""Reconcile the film index, column assignments and the measured frames."""
import hashlib,csv,json,struct
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-feedback'
meta=json.loads((out/'receipt.json').read_bytes())
holds={352,354,355,356,401,550}|{v['clock'] for v in meta['snapshots'].values()}
info=json.loads((out/'clip.json').read_bytes())
assert info['sources']==meta['traces'] and info['fps']==12
for f,h in info['hashes'].items():
    file=out/f
    assert hashlib.sha256(file.read_bytes()).hexdigest()==h
    if f.endswith('.png'):assert struct.unpack('>II',file.read_bytes()[16:24])==(1280,960)
import numpy as np
ref=out.parent/'rise-load-timing'
m=json.loads((ref/'receipt.json').read_bytes())
for t,s in meta['snapshots'].items():
    for folder,trace in [(ref,m),(out,meta)]:
        assert hashlib.sha256((folder/(t+'.npz')).read_bytes()).hexdigest()==trace['traces'][t]
    with np.load(ref/(t+'.npz')) as src,np.load(out/(t+'.npz')) as z:
        assert len(src['pre_q'])==s['clock']-175
        assert z['q'].shape==(4,551-s['clock'],21)
        np.testing.assert_array_equal(z['q'][:,0],np.stack([src['q'][0,0]]*4))
expected=[]
with (out/'motion.csv').open() as f:lookup={(r['tag'],r['arm'],int(r['k'])):int(r['k'])-meta['snapshots'][r['tag']]['clock'] for r in csv.DictReader(f)}
for k in [*range(175,300,4),*range(300,431),*range(431,550,2),550]:
    for tag,snap in meta['snapshots'].items():
        if k<snap['clock']:continue
        arms=[snap['order'][j] for j in info['order'][tag]]
        assert [x[-1] for x in arms]==list('abab') and arms==['original-a','original-b','alternate-a','alternate-b']
        assert [lookup[tag,arm,k] for arm in arms]==[k-snap['clock']]*4
    expected.extend([k]*(9 if k in holds else 1))
assert info['frames']==expected
print('Verified',len(expected),'frame indices, measured state sources and media checksums')
