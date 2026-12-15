"""Reconcile the film index, column assignments and the measured frames."""
import hashlib,csv,json,struct
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-second-knee'
meta=json.loads((out/'receipt.json').read_bytes())
holds={401,550}|{v['first'] for v in meta['branches'].values()}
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
        assert z['q'].shape==(4,551-meta['branches'][t]['first'],21)
        assert z['pre_q'].shape==(4,meta['branches'][t]['first']-s['clock'],21)
        # The shared prefix starts at the parent snapshot, not at the second command.
        i=meta['worlds'].index(int(t))
        assert meta['branches'][t]['origin']==s['clock']
        for key in ('q','v'):
            common=z['pre_'+key]
            np.testing.assert_array_equal(common[:,0],np.stack([src[key][0,0]]*4))
            np.testing.assert_array_equal(common,np.repeat(common[:1],4,axis=0))
            np.testing.assert_array_equal(z[key][:,0],z['start_'+key][:,i])
            np.testing.assert_array_equal(z[key][:,0],np.repeat(z[key][:1,0],4,axis=0))
        for j in range(4):
            line=np.concatenate([src['pre_q'],z['pre_q'][j],z['q'][j]])
            assert line.shape==(550-175+1,21)
            np.testing.assert_array_equal(line[meta['branches'][t]['first']-175],z['start_q'][j,i])
expected=[]
with (out/'motion.csv').open() as f:lookup={(r['tag'],r['arm'],int(r['k'])):int(r['k'])-meta['branches'][r['tag']]['first'] for r in csv.DictReader(f)}
for k in [*range(175,300,4),*range(300,431),*range(431,550,2),550]:
    for tag,snap in meta['snapshots'].items():
        first=meta['branches'][tag]['first']
        if k<first:continue
        arms=[snap['order'][j] for j in info['order'][tag]]
        assert [x[-1] for x in arms]==list('abab') and arms==['baseline-a','baseline-b','probe-a','probe-b']
        assert [lookup[tag,arm,k] for arm in arms]==[k-first]*4
    expected.extend([k]*(9 if k in holds else 1))
assert info['frames']==expected
print('Verified',len(expected),'frame indices, measured state sources and media checksums')
