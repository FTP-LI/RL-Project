"""Exercise the packaged policy with its action-specific settings in an isolated offline directory."""
from pathlib import Path
import csv,hashlib,io,json,sys,tarfile,tempfile,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/offline-slot-rehearsal'
def sha(data):return hashlib.sha256(data).hexdigest()
def read(name):return json.loads(name.read_bytes())
def main(tmp):
    meta=read(OUT/'packages.json')
    file=ROOT/'artifacts/packages/board/ai-unoq-0.3.6/xgoduck-ai-unoq-full.zip'
    assert sha(file.read_bytes())==meta["source"]=="da76986c0de9f1150103ee1e226ac663602c36947431ef22add971462cae99ed"
    with zipfile.ZipFile(file) as z:archive=z.read('xgoduck-ai-0-3-6-unoq.ard')
    with tarfile.open(fileobj=io.BytesIO(archive)) as app:
        for n in ["policy.py","rl_core.py","controller.py"]:
            b=app.extractfile('xgoduck-ai-0-3-6-unoq/src/python/'+n).read()
            if n=="controller.py":source=b.decode('utf-8-sig')
            else:(tmp/n).write_bytes(b)
    # Only inspect the controller source. Never import the board controller or open a serial device.
    a=source.index('def _standard_models')
    assert 'self.roulade_policy' in source[a:a+220] and 'ROULADE_ALPHA = 0.05' in source
    assert 'self._apply_alphas_locked(ROULADE_ALPHA, ROULADE_ALPHA)' in source
    assert "self.policy_needs_reset = name != 'stand'" in source and 'selected.reset_action_filter()' in source
    assert 'ROULADE_S = 1.7' in source
    sys.path.insert(0,str(tmp))
    import rl_core as core
    from policy import Policy
    assert Path(core.__file__).resolve().parent==tmp.resolve()
    blob=ROOT/'artifacts/packages/project/pc-low-friction-2247.zip'
    assert sha(blob.read_bytes())==next(v['sha256'] for v in meta["packages"] if v["name"]==blob.name)
    with zipfile.ZipFile(blob) as z:data=z.read('models/trained-solved-load-roll.onnx')
    assert sha(data)==meta["slots"]["trained-solved-load-roll"]
    path=tmp/'xgoduck_roulade.onnx';path.write_bytes(data)
    cases=OUT.parent/'roll-boundary-77'
    assert sha((cases/'roll-inputs.npz').read_bytes())==meta['roll_sha256']
    assert sha((cases/'roll-targets.npz').read_bytes())==meta['target_sha256']
    x=np.load(cases/'roll-inputs.npz')['obs']
    y=np.rad2deg(np.load(cases/'roll-targets.npz')['targets'])
    rows=[]
    for label,home,change in [('loaded',False,False),('active',False,True),('active_model_home',True,True)]:
        p=Policy();ok,msg=p.load(path,use_model_home=home);assert ok,msg
        assert (p.action_alpha,p.action_alpha_head)==(.35,.45)
        if change:p.set_action_alphas(leg=.05,head=.05)
        for w,world in enumerate((77,196,775)):
            p.reset_action_filter()
            assert not p.prev_action.any() and not p._act_filt.any()
            for i,row in enumerate(x[w]):
                q=np.zeros(15,np.float32);v=q.copy()
                q[core.POLICY_INDEX]=np.rad2deg(row[6:20]);v[core.POLICY_INDEX]=np.rad2deg(row[20:34])
                before=p._act_filt.copy()
                action=p.infer(row[3:6],row[:3],q,v,np.zeros(3,np.float32),np.zeros(4,np.float32))
                if change:np.testing.assert_allclose(action,.05*before+.95*p.prev_action,atol=2e-6,rtol=0)
                diff=abs(np.array(p.action_to_deg(action))[core.POLICY_INDEX]-y[w,i])
                rows.append(dict(setting=label,world=world,k=601+i,leg=p.action_alpha,head=p.action_alpha_head,
                    model_home=int(home),mae_deg=float(diff.mean()),max_deg=float(diff.max()),joint_index=int(diff.argmax())))
        part=[v for v in rows if v['setting']==label]
        print(label,len(part),round(np.mean([v['mae_deg'] for v in part]),6),max(part,key=lambda v:v['max_deg']))
    with (OUT/'parity.csv').open(encoding='utf8') as f:prior=[float(x['mae_deg']) for x in csv.DictReader(f) if x['home']=='runtime']
    np.testing.assert_allclose(prior,[v['mae_deg'] for v in rows if v['setting']=='loaded'],rtol=0,atol=1e-5)
    with (OUT/'switch.csv').open('w',encoding='utf8',newline='') as f:
        t=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");t.writeheader();t.writerows(rows)
if __name__=='__main__':
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:main(Path(tmp))
