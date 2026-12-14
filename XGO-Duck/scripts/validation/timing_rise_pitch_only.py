"""Distinguish same-state command change from ordinary divergence between independently solved arms."""
from pathlib import Path
import csv,json,sys,numpy as np,hashlib
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-only'
roles=['selected-first','selected-repeat','pitch-only']
def rows(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
events=rows('handoff.csv');worlds=sorted(set(int(r['world']) for r in events))
dest=out/'handoff-traces.npz'
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import window,motor,verified,read
    node=read(base/'project.json')['goal_execution']['rise_pitch_only']
    f=verified(base/node['collection'],node['collection_sha256'])
    ledger=read(f)
    stack=[]
    for role in roles:
        b=ledger['branches'][role];folder=f.parent/role
        a=window(folder,b,342,430);u,obs=motor(folder,b)
        p=folder/'pivot-journal'
        support=read(verified(p/'support.json',b['support.json']))['loads']
        assert [r['k'] for r in support]==list(range(342,431))
        assert all(r['ids']==worlds for r in support)
        stack.append(dict(q=a['qpos'][:,worlds],v=a['qvel'][:,worlds],u=u[242:331,worlds],
             sensors=obs[242:331,worlds,:6],bw=np.array([r['loads'] for r in support])))
    for k in ['q','v']:
        # The recorded 342nd state of the other arms is before physical restoration.
        with np.load(base/'records/reports/rise-pitch-memory/handoff-traces.npz') as frozen:
            np.testing.assert_array_equal(frozen['worlds'],worlds)
            for r in stack:r[k][0]=frozen[k][0,0]
    for i,role in enumerate(roles):
        with np.load(verified(f.parent/role/'substeps.npz',ledger['branches'][role]['substeps'])) as src:
            np.testing.assert_array_equal(src['ids'],worlds)
            for key,name in [('q','qpos'),('v','qvel')]:
                np.testing.assert_array_equal(src['begin_'+name],stack[i][key])
                np.testing.assert_array_equal(src['post_'+name][4::5],stack[i][key][1:])
                np.testing.assert_array_equal(src['pre_'+name][1:],src['post_'+name][:-1])
            np.testing.assert_array_equal(src['target'],stack[i]['u'][:-1].repeat(5,axis=0))
            np.testing.assert_allclose(src['begin_bw'][:,:,1:],stack[i]['bw'],rtol=0,atol=1e-6)
    print('Checked 13200 native solver steps')
    payload=read(verified(f.parent/'decision.json',ledger['decision_sha256']))
    receipt=dict(saved=payload,receipts=ledger['decision_restore'])
    (out/'restore.json').write_text(json.dumps(receipt,indent=2)+'\n')
    np.savez_compressed(dest,worlds=worlds,roles=roles,**{k:np.stack([r[k] for r in stack]) for k in stack[0]})
with np.load(dest) as z:data=dict(z)
assert data['worlds'].tolist()==worlds and data['roles'].tolist()==roles
proof=json.loads((out/'restore.json').read_bytes())
assert proof['saved']==json.loads((out.parent/'rise-pitch-memory/restore.json').read_bytes())['saved']
assert proof['saved']['control']==342 and proof['saved']['proof']['physical']['counters']==[342,1710]
assert set(proof['receipts'])==set(roles)
for role in roles:
    assert proof['receipts'][role]==dict(physical=proof['saved']['proof'],planner=proof['saved']['memory'])
for v in data['sensors'][1:]:np.testing.assert_array_equal(v[0],data['sensors'][0,0])
v=data['v'];u=data['u'];loads=data['bw']
assert v.shape==(3,89,10,20) and u.shape==(3,89,10,14)
for r in rows('gate.csv'):
    i=roles.index(r['role']);j=worlds.index(int(r['world']));k=int(r['k'])-342
    np.testing.assert_allclose([float(r['left']),float(r['right'])],loads[i,k,j,1:],atol=1e-6)
    assert abs(loads[i,k,j,0]-float(r['head']))<1e-6
summary=[]
def first(x,threshold):
    hit=np.flatnonzero(x>threshold)
    return 342+int(hit[0]) if len(hit) else ''
for j,w in enumerate(worlds):
    c=next(r for r in events if r['role']==roles[2] and int(r['world'])==w)
    row=dict(world=w,effect=c['first_effect'])
    for i,n,label in [(0,1,'ab'),(0,2,'ac'),(1,2,'bc')]:
        row[label+'_body']=first(abs(v[i,:,j,3:6]-v[n,:,j,3:6]).max(1),2e-5)
        row[label+'_target']=first(abs(u[i,:,j]-u[n,:,j]).max(1),2e-5)
    summary.append(row)
dest=out/'onsets.csv'
if '--extract' in sys.argv:
    with dest.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n');wr.writeheader();wr.writerows(summary)
assert rows(dest.name)==[{k:str(v) for k,v in r.items()} for r in summary]
print('Verified 3 restores,',len(worlds),'planned paths,',int(np.prod(u.shape[:3])),'packet times')
