"""Exercise fault-inhibited switching at the archived roll boundary, on temporary copies only."""
import io, json, hashlib, sys, tempfile, tarfile, zipfile
from pathlib import Path
import numpy as np
import onnxruntime as ort

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
import boundary_stand_brief_lift as gates
out=gates.out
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
    log=json.loads(gates.checked(gates.raw/'collection.json',gates.parent['collection']).read_bytes())
    rows=[]
    for role in gates.roles:
        z=gates.load(role);on=gates.ontime_flags(z)
        item,=[a for a in log['branches'][role]['boundaries'] if a['control']==600]
        with np.load(gates.checked(gates.raw/role/item['file'],item['sha256'])) as arr:
            np.testing.assert_array_equal(arr['mode'],z['mode'][1])
            for w in gates.focus:
                old,packets=gates.payload(z,w)
                rows.append((old,packets,z['mode'][1,w]==3,on[w],arr['observed'][w,:6].copy()))
    def open_all():
        engines=[]
        for s in slots:
            x=policy.Policy()
            ok,msg=x.load(paths[s],use_model_home=False);assert ok,msg
            engines.append(x)
        return engines
    def request(model,row):
        _,packets,_,_,imu=row
        data=packets[0];q=np.zeros(15,np.float32);v=q.copy()
        q[core.POLICY_INDEX]=np.rad2deg(data.angles)
        v[core.POLICY_INDEX]=np.rad2deg(data.velocities)
        model.reset_action_filter()
        y=np.asarray(model.action_to_deg(model.infer(imu[3:6],imu[:3],q,v)))
        assert y.shape==(15,) and y[core.MOUTH_INDEX]==0 and np.isfinite(y).all()
        return y[core.POLICY_INDEX].copy()
    def install(payload,hashes):
        verify(payload,hashes)
        for s in slots:paths[s].write_bytes(payload[s])
        actual={s:sha(p.read_bytes()) for s,p in paths.items()}
        assert actual==hashes
        return actual
    def close(engines):
        for m in engines:m.unload()
    def restored(models):return np.stack([[request(m,row) for row in rows] for m in models])
    official=open_all();gold=restored(official);close(official)
    info=dict(hardware_io=False,worlds=gates.focus,roles=gates.roles,runtime=ort.__version__,project=new_sha)
    results=dict(gold=gold)
    for fault_idx,fault in enumerate(gates.faults[1:],1):
        install(proposed,new_sha)
        active=open_all()
        checks=[];approved=[];trial=[]
        for i,row in enumerate(rows):
            old,samples,allowed,timely,_=row
            probe=gates.SwitchCheck()
            if probe.check(old,samples[0],allowed,timely)[0]:
                trial.append(request(active[2],row));approved.append(i)
            assert not probe.check(old,samples[fault_idx],allowed,timely)[0] and probe.locked
            assert not probe.check(old,samples[0],True,True)[0] and probe.locked
            checks.append(probe)
        if fault_idx==1:
            results.update(eligible=np.asarray(approved),trial=np.stack(trial))
        else:np.testing.assert_array_equal(results['trial'],np.stack(trial))
        tamper=dict(factory);tamper['walk']=tamper['walk'][:-1]
        try:install(tamper,gold_sha)
        except ValueError:pass
        else:raise AssertionError('invalid bytes accepted')
        assert all(sha(paths[s].read_bytes())==new_sha[s] for s in slots)
        close(active);actual=install(factory,gold_sha)
        engines=open_all();outputs=restored(engines)
        for j,guard in enumerate(checks):
            bad=outputs[:,j].copy();bad[0,0]+=1.
            try:guard.restored(actual,gold_sha,bad,gold[:,j])
            except ValueError:pass
            else:raise AssertionError('mismatch accepted')
            assert guard.locked
            guard.restored(actual,gold_sha,outputs[:,j],gold[:,j]);assert not guard.locked
        close(engines)
        info[fault]=dict(restored=actual,rejected=True,locked=len(checks),verified=len(checks))
        results[fault]=outputs
        print(fault,len(approved),'allowed trials on valid input;',len(checks),'locked and restored')
    np.savez_compressed(out/'requests.npz',**results)
    info['requests']=sha((out/'requests.npz').read_bytes())
    (out/'rollback.json').write_bytes((json.dumps(info,indent=2)+'\n').encode())
if __name__=='__main__':
    assert sys.flags.isolated
    with tempfile.TemporaryDirectory(prefix='duck-offline-roll-') as td:main(Path(td))
