"""Separately check fixed 4ms simulator inputs and first unequal solve outputs."""
from audit_rise_replay_momentum import *
def gather(meta,t):
    z=export(meta,t,raw/'motor')
    a=[];b=[]
    for label in order(t):
        with np.load(raw/'motor'/(label+'-solves.npz')) as tail:
            a.append(tail['reaction']);b.append(tail['requested'])
    return dict(**z,reaction=np.stack(a),requested=np.stack(b))
def run():
    file=out/'motor.json'
    if '--export' in sys.argv:
        meta=read(raw/'motor/results.json');meta['traces']={}
        for t in tags:
            x=gather(meta,t);dest=out/('motor-'+t+'.npz')
            np.savez_compressed(dest,**x);meta['traces'][t]=sha(dest)
        file.write_bytes((json.dumps(meta,indent=2)+'\n').encode())
    meta=read(file);before=read(out/'receipt.json')
    assert meta['elapsed_controls']==480 and meta['physics_steps']==2400
    assert meta['snapshots']==before['snapshots'] and len(meta['arms'])==48
    pairs=[];gaps=[];counts=[]
    for t in tags:
        z=load(out/('motor-'+t+'.npz'),meta['traces'][t]);f=fixed(t)
        for col in ['received','target','ticks']:np.testing.assert_array_equal(z[col],f[col])
        codes=order(t)
        for i,label in enumerate(codes):
            assert meta['arms'][label]['batch']==before['arms'][label]['batch']
            j=0 if label.endswith('a') else 1
            np.testing.assert_array_equal(z['ctrl'][i,:,:14],f['ctrl'][j,:,:14])
        part=verify(meta,t,z);pairs+=part
        for w in ('command','handoff','all'):
            for cat in ('same','different'):
                ss=[x for x in part if x['kind']==cat and x['window']==w]
                assert len(ss)==8
                counts.append(dict(tag=t,window=w,kind=cat,solves=sum(x['n'] for x in ss),head=sum(x['head_count'] for x in ss),
                    feet=sum(x['foot_count'] for x in ss),head_pairs=sum(bool(x['head_count']) for x in ss),foot_pairs=sum(bool(x['foot_count']) for x in ss)))
        for rec in part:
            if rec['kind']!='same' or rec['window']!='all':continue
            i,j=codes.index(rec['one']),codes.index(rec['two'])
            def first(a,eps=0):
                return onset(np.max(abs(a[i]-a[j]),axis=-1)>eps)
            assert first(z['ctrl'][:,:,:14])==''
            gaps.append(dict(tag=t,one=codes[i],two=codes[j],warm=first(z['ctrl'][:,:,14:]),input=first(z['ctrl'][:,:,:14]),
                requested=first(z['requested']),constraint=first(z['reaction'][:,:,:20]),actuator=first(z['reaction'][:,:,20:40]),
                acceleration=first(z['reaction'][:,:,40:]),velocity=first(z['state'][:,:,21:]),position=first(z['state'][:,:,:21]),
                head=rec['head_ms'],feet=rec['foot_ms']))
    for name,rows in [('motor-counts',counts),('motor-pairs',pairs),('onsets',gaps)]:emit(name,rows)
    print('Verified 48 fixed drive trials, 2400 solver inputs,',len(gaps),'within-sequence comparisons')
if __name__=='__main__':run()
