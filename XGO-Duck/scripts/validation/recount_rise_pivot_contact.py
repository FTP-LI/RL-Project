"""Read back same-state contact probes. Raw 896-way environment stays local."""
from pathlib import Path
import hashlib,json,sys,numpy as np,io,csv
base=Path(__file__).resolve().parents[2]
stage='rise-pivot-contact'
raw=base/'records/evaluations'/stage
out=base/'records/reports'/stage
cfg=json.loads((base/'configs/experiments/rise_pivot_contact.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,h):
    assert sha(p)==h,p
    with np.load(p) as f:return dict(f)
ref=out.parent/'rise-contact-pair'
assert sha(ref/'receipt.json')==cfg['sources']['records/reports/rise-contact-pair/receipt.json']
prior=json.loads((ref/'receipt.json').read_bytes())
def main():
    if '--export' in sys.argv:
        info=json.loads((raw/'progress.json').read_bytes())
        assert not (raw/'results.json').exists() and len(info['arms'])==12
        info.update(exit_code=1,partial=True,observed_controls=2651,physics_steps=5*info['elapsed_controls'],
                    incomplete='465-original-a',progress_sha256=sha(raw/'progress.json'))
        info['snapshots'].pop('465')
        info['traces']={}
        for tag,snap in info['snapshots'].items():
            loc=info['worlds'].index(int(tag));records=[]
            for role in snap['order']:
                key=tag+'-'+role;arm=info['arms'][key]
                src=load(raw/(key+'.npz'),arm['sha256'])
                end=load(raw/(key+'-550.npz'),arm['tail'])
                x={}
                np.testing.assert_array_equal(src['k'],np.arange(snap['clock'],550))
                for field in ('q','v','prev','loads','feet','obs','head','target','received','policy','motor'):
                    a=src[field]
                    if field!='motor':x['initial_'+field]=a[0]
                    if field in end:a=np.concatenate([a,end[field][None]])
                    x[field]=a[:,loc]
                for field in ['count','contacts','constraint','rot','com','load_newton','weight','sub','ticks']:x[field]=end[field]
                records.append(x)
            n=max(len(a['contacts'][0]) for a in records)
            for a in records:a['contacts']=np.pad(a['contacts'],[(0,0),(0,n-a['contacts'].shape[1]),(0,0)])
            f=out/(tag+'.npz')
            np.savez_compressed(f,**{k:np.stack([a[k] for a in records]) for k in records[0]})
            info['traces'][tag]=sha(f)
        (out/'receipt.json').write_text(json.dumps(info,indent=2)+'\n',newline='\n')
    meta=json.loads((out/'receipt.json').read_bytes())
    assert not meta['learning_updates'] and not meta['hardware_io']
    assert meta['seed']==1257 and meta['worlds']==prior['worlds'] and meta['simulated']==896 and meta['other_playback']==886
    assert meta['parent']==cfg['parent_hash'] and meta['order']==prior['order']==cfg['order']
    assert list(meta['snapshots'])==cfg['tags'][:3]==['297','677','439']
    assert meta['elapsed_controls']==2452 and meta['physics_steps']==12260
    assert meta['partial'] and meta['exit_code']==1 and cfg['max_controls']==3248 and meta['observed_controls']==2651
    assert len(meta['arms'])==12 and sum(x['last']-x['first']+1 for x in meta['arms'].values())==2452
    lo,hi=np.array(prior['limits'],np.float32).T;tol=np.deg2rad(2.)
    rows=[]
    for tag,snap in meta['snapshots'].items():
        assert snap==prior['snapshots'][tag]
        h=meta['worlds'].index(int(tag));start=snap['clock']
        z=load(out/(tag+'.npz'),meta['traces'][tag])
        old=load(ref/(tag+'.npz'),prior['traces'][tag])
        assert all(np.isfinite(x).all() for x in z.values())
        for field in [k for k in z if k.startswith('initial_')]:
            np.testing.assert_array_equal(z[field],old[field])
        np.testing.assert_allclose(z['target'],z['received'],atol=2e-5,rtol=0)
        np.testing.assert_allclose(z['prev'][:,1:],z['received'],atol=2e-5,rtol=0)
        assert abs(z['prev'][:,:-1]-z['target']).max()<=.040002
        for i,role in enumerate(snap['order']):
            arm=meta['arms'][tag+'-'+role]
            assert arm['restore']['motion']==snap['motion'] and arm['restore']['physical']==snap['proof']['physical']
            assert arm['entry']==arm['first']==start and arm['last']==549
            assert arm['applied']==(tag!='465' and role.startswith('alternate'))
            for k in ('q','v','obs','feet','prev','head','received','target','loads'):
                np.testing.assert_array_equal(z[k][i,0],old[k][i,0])
            ticks=z['ticks'][i]
            np.testing.assert_array_equal(ticks,np.repeat(np.r_[start:start+10,360:424],5))
            a=z['sub'][i];idx=ticks[::5]-start
            q=z['q'][i];v=z['v'][i]
            np.testing.assert_array_equal(a[::5,:21],q[idx]);np.testing.assert_array_equal(a[::5,21:41],v[idx])
            np.testing.assert_array_equal(a[4::5,46],v[idx+1,18])
            np.testing.assert_array_equal(a[4::5,54],q[idx+1,10])
            np.testing.assert_allclose(a[50:,47:50],z['load_newton'][i,:,1:4]/z['weight'][i],atol=2e-6)
            tilt=np.degrees(np.arccos(np.clip(1-2*np.square(q[:,4:6].astype(float)).sum(1),-1,1)))
            speed=np.linalg.norm(v[:,3:6],axis=1)
            joint=((q[:,7:]>=lo-tol)&(q[:,7:]<=hi+tol)).all(1)
            masks=dict(tilt=tilt<=15,speed=speed<=1,height=abs(q[:,2]-.139158)<=.02,
                       left=z['feet'][i,:,0],right=z['feet'][i,:,1],joint=joint)
            assert len(q)==551-start
            lost=np.flatnonzero(~np.logical_and.reduce(list(masks.values()))[-150:])
            delta=np.flatnonzero(np.max(abs(q-old['q'][i]),axis=1)>1e-5)
            rows.append(dict(tag=tag,arm=role,first=start,applied=int(arm['applied']),stable=150-len(lost),
                        missed_first=401+lost[0] if len(lost) else '',missed_last=401+lost[-1] if len(lost) else '',
                        first_q_gap=start+delta[0] if len(delta) else '',**{k:int((~v[-150:].astype(bool)).sum()) for k,v in masks.items()}))
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    f=out/'scores.csv'
    if '--export' in sys.argv:f.write_text(buf.getvalue(),newline='\n')
    assert f.read_text()==buf.getvalue()
    print('Verified 12 snapshot restorations, 2452 controls and 1800 scored states.')
if __name__=='__main__':main()
