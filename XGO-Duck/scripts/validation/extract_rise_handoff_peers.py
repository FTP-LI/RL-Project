"""Extract the seven matched supine paths from original, checksum-verified logs."""
from audit_rise_handoff_peers import *
def export():
    folder=root/'records/evaluations'/src.name
    check(folder/'collection.json',cfg['collection'])
    col=json.loads((folder/'collection.json').read_bytes())
    ids=sorted(i for r,i in w if r==roles[0])
    data=[]
    for r in roles:
        b=col['branches'][r];p=folder/r
        arr=[]
        for file in b['chunks']:
            if file['first']>430 or file['last']<330:continue
            check(p/file['file'],file['sha256'])
            with np.load(p/file['file']) as z:
                mask=(z['control']>=330)&(z['control']<=430)
                arr.append(np.concatenate([z[k][mask][:,ids,:] for k in ['qpos','qvel']],axis=-1))
        a=np.concatenate(arr);assert a.shape==(101,7,41)
        pre=p/'pre-roll-standing.npz';check(pre,b['standing_sha256'])
        with np.load(pre) as z:
            obs=z['actor_input'][230:331][:,ids]
            prev=z['actual_target'][229:330][:,ids]
            cmd=z['actual_target'][230:331][:,ids]
        log=p/'pivot-journal'/'support.json'
        check(log,b['support.json'])
        traces=json.loads(log.read_bytes())['traces']
        for j,i in enumerate(ids):
            for key,field in [('previous',prev),('sent',cmd)]:
                np.testing.assert_allclose([x[key] for x in traces[str(i)]],field[:,j],atol=2e-5,rtol=0)
        data.append(np.concatenate([a,obs,prev,cmd],axis=-1))
    x=np.stack(data)
    assert x.shape==(4,101,7,130)
    np.savez_compressed(out/'readings.npz',q=x[:,:,:,:21],v=x[:,:,:,21:41],obs=x[:,:,:,41:102],prev=x[:,:,:,102:116],cmd=x[:,:,:,116:],ids=ids)
    print('Checked',x.shape)
if __name__=='__main__':export()
