"""Use the first changed command on each pair, never its outcome, to bound prefix comparisons."""
from screen_rise_sagittal_return import *
import itertools
raw=root/'records/evaluations'/out.name
roles=['selected-first','selected-repeat','phase-a','phase-b']
info=read(out/'packet.json')
roster=sorted(int(w) for w in info['stable'][roles[0]])
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import window,motor
    node=read(root/'project.json')['goal_execution']['rise_sagittal_return']
    meta=read(checked(root/node['collection'],info['collection']))
    qs=[];us=[]
    for role in roles:
        desc=meta['branches'][role];a=window(raw/role,desc,176,401)
        sent,_=motor(raw/role,desc)
        qs.append(a['qpos'][:,roster]);us.append(sent[75:301,roster])
    np.savez_compressed(out/'prefix.npz',q=np.stack(qs),u=np.stack(us),ids=roster,roles=roles)
with np.load(out/'prefix.npz') as z:
    assert z['roles'].tolist()==roles and z['ids'].tolist()==roster
    q=z['q'].astype(float);u=z['u'].astype(float)
assert q.shape==(4,226,10,21) and u.shape==(4,226,10,14)
poses=arrays(out/'poses.npz',info['pose_sha256'])
np.testing.assert_array_equal(q[:,154:],poses['q'][:,:72])
actions={(t['role'],int(t['world']),int(t['k'])):t for t in rows(out/'commands.csv')}
first={}
for i,role in enumerate(roles):
    for j,w in enumerate(roster):
        records=[actions[role,w,k] for k in range(330,401)]
        np.testing.assert_allclose(u[i,155:,j,13],[float(t['received']) for t in records],atol=1e-6,rtol=0)
        first[i,w]=next((int(t['k']) for t in records if abs(float(t['normal'])-float(t['received']))>2e-5),401)
table=[]
def start(seq,offset,limit):
    idx=np.flatnonzero(seq>limit)
    return int(offset+idx[0]) if len(idx) else ''
for j,w in enumerate(roster):
    for left,right in itertools.combinations(range(4),2):
        stop=min(first[left,w],first[right,w])
        # u[0] is the action at 175. q[0] is the resulting state read at 176.
        n=stop-175
        du=abs(u[left,:n,j]-u[right,:n,j]).max(1)
        dq=abs(q[left,:n,j]-q[right,:n,j]).max(1)
        assert du[0]==0
        table.append(dict(world=w,a=roles[left],b=roles[right],through_action=stop-1,through_state=stop,
             first_q_exact=start(dq,176,0),first_command_exact=start(du,175,0),
             first_q_above_tol=start(dq,176,2e-5),first_command_above_tol=start(du,175,2e-5),
             max_abs_q=dq.max(),max_abs_command=du.max(),q_at_end=dq[-1]))
common.emit('divergence',table)
print('Compared',len(table),'pairs before any changed command')
