"""Track when measured state and sent commands split after restoring the same k175 snapshot."""
from pathlib import Path
import json,numpy as np,csv,sys
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-blend-window'
cfg=json.loads((base/'configs/experiments/rise_blend_window.json').read_bytes())
raw=out/'prefix.npz'
proof=json.loads((out/'restore.json').read_bytes())
assert list(proof)==cfg['arms']
assert all(x==proof['selected-first'] for x in proof.values())
meta=proof['selected-first']
score=json.loads((out.parent/'rise-pitch-sum/comparison.json').read_bytes())
assert meta['physical']['physical']['counters']==[175,875]
assert meta['physical']['physical']['state_sha256']==score['physical']
assert meta['physical']['controller_sha256']==score['controller'] and meta['planner']==score['memory']
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import verified,read,window,motor
    n=read(base/'project.json')['goal_execution']['rise_pitch_sum']
    f=verified(base/n['collection'],n['collection_sha256'])
    stack=[]
    for role in cfg['arms']:
        b=read(f)['branches'][role]
        a=window(f.parent/role,b,175,360)
        u,_=motor(f.parent/role,b)
        stack.append(dict(q=a['qpos'][:,cfg['worlds']],v=a['qvel'][:,cfg['worlds']],
                    target=u[75:261,cfg['worlds']],feet=a['original_feet'][:,cfg['worlds']]))
    np.savez_compressed(raw,**{k:np.stack([s[k] for s in stack]) for k in stack[0]})
with np.load(raw) as z:data=dict(z)
with np.load(out.parent/'rise-pitch-sum/timing.npz') as z:
    for field in ['q','v','target']:np.testing.assert_array_equal(z[field][:,:31],data[field][:,155:])
rows=[]
for i,j in [(0,1),(0,2),(1,2)]:
    for c,world in enumerate(cfg['worlds']):
        for name,u in data.items():
            delta=abs(u[i,:,c].astype(float)-u[j,:,c].astype(float))
            assert np.all(np.isfinite(delta))
            # Row 175 precedes the restore in Entry.action(175). Compare subsequent rows only.
            delta=delta[1:]
            line=dict(world=world,first=cfg['arms'][i],second=cfg['arms'][j],field=name)
            for key,tol in [('any',0),('above_1e-5',1e-5),('above_1e-3',1e-3),('above_1e-2',1e-2)]:
                hit=np.flatnonzero(delta.max(-1)>tol)
                line[key]=int(hit[0])+176 if len(hit) else ''
            rows.append(line)
f=out/'prefix.csv'
if '--extract' in sys.argv:
    with f.open('w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
with f.open() as h:assert list(csv.DictReader(h))==[{k:str(v) for k,v in r.items()} for r in rows]
print('Verified',len(rows),'pairwise onset records, steps 176 through 360')
