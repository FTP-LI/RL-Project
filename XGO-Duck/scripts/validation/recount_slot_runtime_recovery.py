"""Read-only public check. Does not need model files or a device."""
import numpy as np, json, hashlib, io, csv, sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/slot-runtime-recovery'
cfg=json.loads((root/'configs/experiments/slot_runtime_recovery.json').read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
ref=(root/cfg['source']).read_bytes().replace(b'\r\n',b'\n')
assert sha(ref)==cfg['source_hash']
meta=json.loads(ref)
info=json.loads((out/'proof.json').read_bytes())
assert info['package_sha']==[i['sha256'] for i in meta['packages']]
assert info['checks']==['missing','altered','swapped'] and not info['hardware_io']
assert info['frames']==25 and info['runtime']==meta['runtime']
assert sha((out/'requests.npz').read_bytes())==info['requests']
expected=next(r['entries'] for r in meta['packages'] if r['name'].startswith('factory-'))
assert [r['count'] for r in info['steps']]==[1,2,3]
buf=io.StringIO()
w=csv.writer(buf,lineterminator='\n')
w.writerow(['files_changed','slot','file_sha_matches','old_session_equals_before','max_file_only_deg','max_reloaded_deg'])
with np.load(out/'requests.npz') as data:
    gold=data['gold']
    assert gold.shape==(3,25,14) and np.isfinite(gold).all()
    for item in info['steps']:
        n=item['count']
        np.testing.assert_array_equal(data[f'before_{n}'],data[f'file_only_{n}'])
        np.testing.assert_array_equal(data[f'reloaded_{n}'],gold)
        for i,s in enumerate(cfg['slots']):
            assert item['sha256'][s]==expected['xgoduck_'+s+'.onnx']
            old=data[f'file_only_{n}'][i]
            assert np.isfinite(old).all()
            diff=float(abs(old-gold[i]).max())
            assert (diff>0)==(i<n)
            w.writerow([n,s,1,1,round(diff,6),float(abs(data[f'reloaded_{n}'][i]-gold[i]).max())])
target=out/'comparison.csv'
if '--write' in sys.argv:target.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert target.read_text(encoding='utf8')==buf.getvalue()
print('Verified 9 restored file receipts and 3150 reloaded requests against the archived factory outputs')
