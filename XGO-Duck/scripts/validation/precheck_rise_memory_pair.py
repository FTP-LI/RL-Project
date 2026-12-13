"""Exercise the exact controller step on archived early observations without running physics."""
from pathlib import Path
import numpy as np,ast,csv,json,hashlib
root=Path(__file__).resolve().parents[2]
scripts=root/'scripts/validation'
source=root/'records/evaluations/rise-early-integral'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Import just the two step implementations. This avoids constructing the full WSL training stack.
ns=dict(np=np)
for name,klass in [('check_getup_early_settled_dwell','Replay'),('run_rise_memory_pair','Meter')]:
    f=scripts/(name+'.py')
    tree=ast.parse(f.read_text(encoding='utf8'))
    item=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==klass)
    item.body=[n for n in item.body if isinstance(n,ast.FunctionDef) and n.name=='step']
    exec(compile(ast.Module(body=[item],type_ignores=[]),str(f),'exec'),ns)
cfg=read(root/'configs/experiments/rise_early_integral.json')
legs=np.array([i for i,n in enumerate(cfg['walking']['joint_names']) if n.startswith(('left_','right_'))])
params=dict(legs=legs,addr=np.arange(14)+7,limits=np.array(cfg['environment']['joint_limits'],np.float32))
summary=root/'records/reports/rise-integral-memory/history.csv'
with summary.open() as z:events={(p['role'],int(p['world']),int(p['k'])):p for p in csv.DictReader(z)}
assert len(events)==755
checks=0
for arm,b in read(source/'collection.json')['branches'].items():
    f=source/arm/'pivot-journal/early.json'
    assert sha(f)==b['early.json']
    for w,packets in read(f).items():
        for retention in (1.,.9):
            ctrl=ns['Meter']()
            ctrl.r=params;ctrl.retain=retention;ctrl.early=[]
            ctrl.integral=np.zeros(14,np.float32)
            path=np.zeros((200,14),np.float32)
            sent=np.array(packets[0]['previous'],np.float32)
            for packet in packets:
                k=packet['k'];clock=packet['clock']
                path[clock-175]=packet['goal']
                # The recording carries the evaluated enable flag. Reconstruct an equivalent tilt for that branch.
                state=np.zeros(21,np.float32);state[2]=packet['height']
                state[3 if packet['enabled'] else 4]=1.
                state[7+legs]=packet['measured']
                sent=ctrl.step(int(w),k,clock-k,path,state,None,None,sent,packet['feet'],None)
                assert ctrl.early[-1]['enabled']==packet['enabled']
                if clock==335:np.testing.assert_array_equal(sent,np.array(packet['normal'],np.float32))
                if retention==1. and arm!='early-integral':
                    np.testing.assert_allclose(sent,packet['sent'],rtol=0,atol=2e-6)
                if retention==.9:
                    e=events[arm,int(w),k]
                    assert abs(float(e['retained_peak'])-abs(ctrl.integral).max())<2e-6
                    assert abs(float(e['delta'])-max(abs(sent-np.array(packet['sent']))))<2e-6
                    checks+=1
assert checks==755
print('Verified 755 candidate steps and first outputs on 30 paths, using recorded enable decisions.')
