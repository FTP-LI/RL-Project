"""Count where a proposed single-frame hold could apply, without resimulating unobserved outcomes."""
from force_rise_turn_wrench import *
out=base/'records/reports/rise-shear-terms'
local=out.parent/'rise-knee-phase'
sources=[out.parent/'rise-knee-batch',out.parent/'rise-turn-wrench']
packet=out/'proposal-inputs.npz'
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import motor,verified
    vals=[];index=[]
    for a,folder in enumerate(sources):
        raw=base/'records/evaluations'/folder.name
        n=read(base/'project.json')['goal_execution'][folder.name.replace('-','_')]
        c=read(verified(raw/'collection.json',n['collection_sha256']))
        for b,r in enumerate(roles):
            command,_=motor(raw/r,c['branches'][r])
            for v in rows(folder/'handoff.csv'):
                if v['role']!=r or not v['entry']:continue
                k,w=int(v['entry']),int(v['world'])
                index.append([a,b,w,k])
                vals.append(command[k-100:k-89,w])
    np.savez_compressed(packet,index=index,commands=vals)
evidence=[]
def record(label,r,w,k,changed,hold,command):
    assert command.shape==(11,14) and np.max(abs(np.diff(command,axis=0)))<=.040002
    last,proposed=command[8:10,13].astype(float)
    delta=proposed-last
    evidence.append(dict(series=label,role=r,world=w,entry=k,hold=hold,phase_changed=int(changed),ankle_8=last,ankle_9=proposed,
        delta=delta,positive=int(delta>0),applicable=int(changed and delta>0)))
with np.load(packet) as t:
    for (a,b,w,k),u in zip(t['index'],t['commands'],strict=True):
        r=roles[b];folder=sources[a]
        v,=[v for v in rows(folder/'handoff.csv') if v['role']==r and v['world']==str(w)]
        x,=[x for x in rows(folder/'focus.csv') if x['role']==r and x['world']==str(w)]
        assert int(v['entry'])==k
        record(['prior','observed'][a],r,w,k,int(v['deferred']),int(x['stable_controls']),u)
meta=read(local/'receipt.json')
for v in rows(local/'scores.csv'):
    if not v['arm'].startswith('alternate'):continue
    r=v['arm'];k=int(v['entry']);s=meta['snapshots'][v['tag']];i=s['order'].index(r)
    with np.load(local/(v['tag']+'.npz')) as t:
        u=t['received'][i,k-s['clock']:k-s['clock']+11]
    record('local',r,int(v['tag']),k,int(v['changed']),int(v['stable']),u)
check(out/'proposal.csv',evidence)
print('Verified',len(evidence),'recorded handoffs with',sum(x['applicable'] for x in evidence),'potential holds')
