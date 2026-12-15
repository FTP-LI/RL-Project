"""Exercise a three-slot rollback only with isolated copies and offline CPU inference."""
import io, json, hashlib, sys, tempfile, tarfile, zipfile
from pathlib import Path
import numpy as np
import onnxruntime as ort

root=Path(__file__).resolve().parents[2]
out=root/'records/reports/slot-runtime-recovery'
cfg=json.loads((root/'configs/experiments/slot_runtime_recovery.json').read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def checked_file(p,expected):
    with p.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==expected,p.name
def verify(payload,expected):
    if set(payload)!=set(expected):raise ValueError('missing or extra slot')
    for slot,b in payload.items():
        if sha(b)!=expected[slot]:raise ValueError('wrong bytes for '+slot)

def main(tmp):
    assert __debug__ and not cfg['hardware_io']
    ref=(root/cfg['source']).read_bytes().replace(b'\r\n',b'\n')
    assert sha(ref)==cfg['source_hash']
    meta=json.loads(ref)
    assert ort.__version__==meta['runtime']
    full=root/'artifacts/packages/board/ai-unoq-0.3.6/xgoduck-ai-unoq-full.zip'
    checked_file(full,meta['source'])
    with zipfile.ZipFile(full) as f:
        blob=f.read('xgoduck-ai-0-3-6-unoq.ard')
    slots=list(cfg['slots'])
    slotnames={s:'xgoduck_'+s+'.onnx' for s in slots}
    with tarfile.open(fileobj=io.BytesIO(blob)) as app:
        for name in ('policy.py','rl_core.py',*slotnames.values()):
            member=app.extractfile('xgoduck-ai-0-3-6-unoq/src/python/'+name)
            (tmp/name).write_bytes(member.read())
    paths={s:tmp/n for s,n in slotnames.items()}
    sys.path.insert(0,str(tmp))
    import rl_core as core
    import policy
    for mod in (policy,core):assert Path(mod.__file__).resolve().parent==tmp.resolve()
    pkgs={p['name']:p for p in meta['packages']}
    def get(name,keys):
        info=pkgs[name]
        p=root/'artifacts/packages/project'/name
        checked_file(p,info['sha256'])
        with zipfile.ZipFile(p) as f:
            assert sorted(f.namelist())==sorted(info['entries'])
            payload={s:f.read(n) for s,n in keys.items()}
        hashes={s:info['entries'][n] for s,n in keys.items()}
        verify(payload,hashes)
        return payload,hashes
    factory,gold_sha=get('factory-policy-slots-d66192d.zip',slotnames)
    proposed,new_sha=get('pc-low-friction-2247.zip',{s:'models/'+n+'.onnx' for s,n in cfg['slots'].items()})
    assert all(factory[s]==paths[s].read_bytes() and factory[s]!=proposed[s] for s in slots)
    checked_file(root/cfg['sample'],meta['scene'])
    with np.load(root/cfg['sample']) as z:rows=z['observed'];home=z['source_home']
    assert rows.shape==(25,61)
    def start(s):
        model=policy.Policy()
        ok,message=model.load(paths[s],use_model_home=False)
        assert ok,message
        return model
    def run(model):
        model.reset_action_filter()
        outputs=[]
        for row in rows:
            q=np.zeros(15,np.float32);dq=q.copy()
            q[core.POLICY_INDEX]=np.rad2deg(row[6:20]+home)
            dq[core.POLICY_INDEX]=np.rad2deg(row[20:34])
            action=model.infer(row[3:6],row[:3],q,dq)
            y=np.asarray(model.action_to_deg(action))
            assert y.shape==(15,) and y[core.MOUTH_INDEX]==0 and np.isfinite(y).all()
            outputs.append(y[core.POLICY_INDEX])
        return np.stack(outputs)
    gold=np.stack([run(start(s)) for s in slots])
    checks=[]
    for case in ['missing','altered','swapped']:
        draft=dict(proposed)
        if case=='missing':del draft['getup']
        if case=='altered':draft['walk']=draft['walk'][:-1]
        if case=='swapped':draft['walk'],draft['getup']=draft['getup'],draft['walk']
        try:verify(draft,new_sha)
        except ValueError:checks.append(case)
        else:raise AssertionError(case)
        verify({s:p.read_bytes() for s,p in paths.items()},gold_sha)
    evidence={};log=[]
    for n in (1,2,3):
        verify(proposed,new_sha)
        for s in slots[:n]:paths[s].write_bytes(proposed[s])
        active=[start(s) for s in slots]
        before=np.stack([run(m) for m in active])
        verify(factory,gold_sha)
        for s in slots:paths[s].write_bytes(factory[s])
        actual={s:sha(p.read_bytes()) for s,p in paths.items()}
        assert actual==gold_sha
        warm=np.stack([run(m) for m in active])
        np.testing.assert_array_equal(warm,before)
        for m in active:m.unload()
        cold=np.stack([run(start(s)) for s in slots])
        np.testing.assert_array_equal(cold,gold)
        assert [not np.array_equal(warm[i],gold[i]) for i in range(3)]==[i<n for i in range(3)]
        evidence.update({f'before_{n}':before,f'file_only_{n}':warm,f'reloaded_{n}':cold})
        log.append(dict(count=n,sha256=actual))
    np.savez_compressed(out/'requests.npz',gold=gold,**evidence)
    record=dict(steps=log,checks=checks,frames=len(rows),runtime=ort.__version__,hardware_io=False,
                package_sha=[i['sha256'] for i in meta['packages']],requests=sha((out/'requests.npz').read_bytes()))
    (out/'proof.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8',newline='\n')
    print('Replayed 3 interruption points with matched factory file hashes and 25 x 14 requests per slot')

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='duck-recovery-') as td:main(Path(td))
