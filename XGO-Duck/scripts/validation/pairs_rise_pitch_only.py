"""Separate solver differences from motor changes in the matched standing test."""
from pathlib import Path
import csv,json,sys,numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-only'
dest=out/'pairs.npz'
worlds=[297,439,677]
roles=['selected-first','selected-repeat','pitch-only']
columns=['pre_qpos','pre_qvel','pre_ctrl','pre_qacc_warmstart','target','qfrc_actuator','qfrc_constraint','post_qvel','solver_niter','nefc','post_bw']
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import verified,read
    node=read(base/'project.json')['goal_execution']['rise_pitch_only']
    path=verified(base/node['collection'],node['collection_sha256']);data=read(path)
    stacks=[]
    for role in roles:
        with np.load(verified(path.parent/role/'substeps.npz',data['branches'][role]['substeps'])) as z:
            select=[z['ids'].tolist().index(w) for w in worlds]
            stacks.append({k:z[k][:130,select] for k in columns})
    np.savez_compressed(dest,worlds=worlds,roles=roles,**{k:np.stack([s[k] for s in stacks]) for k in columns})
with np.load(dest) as f:s=dict(f)
assert s['roles'].tolist()==roles and s['worlds'].tolist()==worlds
with np.load(out/'handoff-traces.npz') as z:
    idx=[z['worlds'].tolist().index(w) for w in worlds]
    for k,key in [('pre_qpos','q'),('pre_qvel','v'),('target','u')]:
        np.testing.assert_array_equal(s[k][:,::5],z[key][:,:26,idx])
np.testing.assert_array_equal(s['post_qvel'][:,:-1],s['pre_qvel'][:,1:])
with (out/'handoff.csv').open() as f:
    effects={int(r['world']):int(r['first_effect']) for r in csv.DictReader(f) if r['first_effect']}
def first(x,limit=0):
    hit=np.flatnonzero(x>limit)
    return int(hit[0]) if len(hit) else ''
output=[]
for j,w in enumerate(worlds):
    for a,b,tag in [(0,1,'AB'),(0,2,'AC'),(1,2,'BC')]:
        def delta(k):return abs(s[k][a,:,j].astype(float)-s[k][b,:,j]).reshape(130,-1)
        def peak(k):return delta(k).max(1)
        for key in ['pre_qpos','pre_qvel','pre_ctrl','pre_qacc_warmstart','target','qfrc_actuator']:
            assert peak(key)[0]==0,(key,w,tag)
        r=dict(world=w,pair=tag,**{k:first(peak(k)) for k in columns})
        feet=delta('post_bw')[:,1:]
        f=first(feet.max(1),.05)
        r.update(initial_constraint=float(peak('qfrc_constraint')[0]),initial_velocity=float(peak('post_qvel')[0]),
            target_above=first(peak('target'),2e-5),load_above=f,site='',a_load='',b_load='',
            first_effect_ms=20*(effects[w]-342) if w in effects else '')
        if f!='':
            axis=feet[f].argmax()
            r.update(site=['head','left','right'][axis],a_load=float(s['post_bw'][a,f,j,1+axis]),
                b_load=float(s['post_bw'][b,f,j,1+axis]))
        output.append(r)
if '--extract' in sys.argv:
    with (out/'pairs.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=output[0],lineterminator='\n')
        wr.writeheader();wr.writerows(output)
with (out/'pairs.csv').open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in x.items()} for x in output]
print('Verified',len(output),'paired comparisons of 130 solves')
