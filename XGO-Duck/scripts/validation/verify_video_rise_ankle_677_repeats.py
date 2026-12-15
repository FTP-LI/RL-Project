"""Reconcile the film index, column assignments and the measured frames."""
import hashlib,csv,json,struct
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-ankle-677-repeats'
meta=json.loads((out/'receipt.json').read_bytes())
holds={350,401,550}|{v['fork'] for v in meta['arms'].values()}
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
        key='677' if folder==ref else t
        assert hashlib.sha256((folder/(key+'.npz')).read_bytes()).hexdigest()==trace['traces'][key]
    with np.load(ref/'677.npz') as src,np.load(out/(t+'.npz')) as z:
        assert len(src['pre_q'])==s['clock']-175
        assert z['q'].shape==(4,551-s['clock'],21)
        np.testing.assert_array_equal(z['q'][:,0],np.stack([src['q'][0,0]]*4))
expected=[]
with (out/'motion.csv').open() as f:lookup={(r['tag'],r['arm'],int(r['k'])):int(r['k'])-meta['snapshots'][r['tag']]['clock'] for r in csv.DictReader(f)}
for k in [*range(347,431),*range(431,550,3),550]:
    for tag,snap in meta['snapshots'].items():
        if k<snap['clock']:continue
        arms=[snap['order'][j] for j in info['order'][tag]]
        assert [x[-1] for x in arms]==list('abab') and arms==['original-a','original-b','alternate-a','alternate-b']
        assert [lookup[tag,arm,k] for arm in arms]==[k-snap['clock']]*4
    expected.extend([k]*(9 if k in holds else 1))
assert info['frames']==expected
print('Verified',len(expected),'frame indices, measured state sources and media checksums')
