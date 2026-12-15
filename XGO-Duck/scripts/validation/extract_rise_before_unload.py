"""Slice 59 real decision states from 34 archived 896-world paths. Never impute missing loads."""
from screen_rise_sagittal_return import root,check_input,checked,sha,read,rows,arrays,np,json,sys,csv
import core_rise_first_hundred as common
prior=root/'records/reports/rise-sagittal-return'
out=prior.parent/'rise-before-unload';common.out=out
cfg=read(root/'configs/experiments/rise_before_unload.json')
for f,h in cfg['sources'].items():check_input(root/f,h)
archive=read(prior/'archives.json')
ids=cfg['worlds'];names=common.cfg['names']
assert cfg['clock']==[342,400] and names[13]=='right_ankle'
step=np.arange(342,401)
runs=[(s,r) for s in list(archive['source'])+[prior.name] for r in
        (['selected-first','selected-repeat','phase-a','phase-b'] if s==prior.name else ['selected-first','selected-repeat'])]
def export():
    traces=[];proof=[]
    for name,role in runs:
        path=root/'records/evaluations'/name
        src=path/role
        h=archive['source'][name]['meta'] if name!=prior.name else read(prior/'packet.json')['collection']
        m=read(checked(path/'collection.json',h))
        assert m['early_restore'][role]==archive['proof']
        b=m['branches'][role]
        audit=dict(source=name,role=role,collection=h,standing=b['standing_sha256'],support=b.get('support.json'),chunks=[])
        with np.load(checked(src/'pre-roll-standing.npz',b['standing_sha256'])) as z:
            # Slice observations before sending the command at k.
            targets=z['actual_target'];o=z['actor_input'][242:301,ids,:34]
            raw=dict(obs=o,prev=targets[241:300,ids],target=targets[242:301,ids])
        trace={k:[] for k in ('qpos','qvel','head_contact')}
        for chunk in b['chunks']:
            if chunk['last']<342 or chunk['first']>400:continue
            with np.load(checked(src/chunk['file'],chunk['sha256'])) as z:
                np.testing.assert_array_equal(z['control'],np.arange(chunk['first'],chunk['last']+1))
                take=np.isin(z['control'],step)
                for k in trace:trace[k].append(z[k][take][:,ids])
            audit['chunks'].append(chunk['sha256'])
        raw.update({k:np.concatenate(v) for k,v in trace.items()})
        raw['loads']=np.full((59,10,3),np.nan,dtype=np.float32)
        raw['head']=np.full((59,10),-1,dtype=np.int8)
        if audit['support']:
            rec=read(checked(src/'pivot-journal/support.json',audit['support']))
            for t in rec['loads']:
                if t['k'] in step:
                    for j,w in enumerate(ids):
                        if w in t['ids']:raw['loads'][t['k']-342,j]=t['loads'][t['ids'].index(w)]
            for key,seq in rec.get('traces',{}).items():
                if int(key) not in ids:continue
                j=ids.index(int(key))
                for t in seq:
                    if t['k'] in step:
                        n=t['k']-342
                        np.testing.assert_allclose(t['sent'],raw['target'][n,j],atol=2e-5,rtol=0)
                        np.testing.assert_allclose(t['feet'],raw['loads'][n,j,1:],atol=2e-5,rtol=0)
                        raw['head'][n,j]=int(t['head'])
        hand=read(checked(src/'pivot-journal/dwell-events.json',b['dwell-events.json']))
        raw['entry']=np.array([next((t['control'] for t in hand[str(w)] if t['entry']),-1) for w in ids])
        mask=prior.parent/name/'conditions.npz';audit['flags']=sha(mask)
        with np.load(mask) as q:raw['stable']=(q['flags'][q['arms'].tolist().index(role),-150:][:,ids]==0).sum(0)
        traces.append(raw);proof.append(audit)
        print('Verified',name,role,'missing loads',int(np.isnan(raw['loads'][:,:,0]).sum()),flush=True)
    file=out/'sources.npz'
    np.savez_compressed(file,**{k:np.stack([row[k] for row in traces]) for k in traces[0]})
    (out/'sources.json').write_bytes((json.dumps(dict(hash=sha(file),inputs=proof),indent=2)+'\n').encode())
def dataset():
    m=read(out/'sources.json')
    z=arrays(out/'sources.npz',m['hash'])
    assert z['obs'].shape==(34,59,10,34) and z['qpos'].shape==(34,59,10,21)
    np.testing.assert_array_equal(z['prev'][:,1:],z['target'][:,:-1])
    for i,rec in enumerate(m['inputs']):
        assert (rec['source'],rec['role'])==runs[i]
        masks=arrays(prior.parent/rec['source']/'conditions.npz',rec['flags'])
        np.testing.assert_array_equal(z['stable'][i],(masks['flags'][masks['arms'].tolist().index(rec['role']),-150:][:,ids]==0).sum(0))
    return z
if __name__=='__main__':
    if '--export' in sys.argv:export()
    z=dataset()
    print('Verified',z['qpos'].shape,'aligned decision states')
