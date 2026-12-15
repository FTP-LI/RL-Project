"""Test on the nine other controller columns after excluding the 677 replay column."""
from analyze_rise_early_spin import *
from verify_rise_spin_steps import scores
import hashlib
common.out=out
assert cfg['exploratory']['k']==397 and cfg['exploratory']['exclude']==[677]
check_input(root/'records/experiments/rise-early-spin/confirm.md',cfg['exploratory']['document'])
folders=['rise-spin-steps','rise-spin-order','rise-second-spin']
def export():
    parts=[]
    for name in folders:
        d=root/'records/evaluations'/name
        m=read(out.parent/name/'receipt.json');assert m['worlds']==[167,223,235,297,346,352,439,465,677,836]
        ix=[j for j,w in enumerate(m['worlds']) if w!=677]
        for key,arm in m['arms'].items():
            x=arrays(d/(key+'.npz'),arm['sha256']);tail=arrays(d/(key+'-550.npz'),arm['tail'])
            np.testing.assert_array_equal(x['k'],np.arange(356,550))
            part={k:np.concatenate([x[k][45:],tail[k][None]])[:,ix] for k in ('q','v','feet')}
            part.update(obs=x['obs'][:42,ix,:3],offset=x['offset'][:42,ix])
            parts.append(part)
    np.savez_compressed(out/'additional.npz',**{k:np.stack([p[k] for p in parts]) for k in parts[0]})
    (out/'additional.json').write_bytes((json.dumps(dict(hash=sha(out/'additional.npz'),
          sources={f:sha(out.parent/f/'receipt.json') for f in folders}),indent=2)+'\n').encode())
if '--export' in sys.argv:export()
ref=read(out/'additional.json')
z=arrays(out/'additional.npz',ref['hash'])
seen={};table=[];i=0
for name in folders:
    m=read(check_input(out.parent/name/'receipt.json',ref['sources'][name]))
    for key in m['arms']:
        for j,w in enumerate(w for w in m['worlds'] if w!=677):
            o=z['obs'][i,:,j].astype(float);off=z['offset'][i,:,j]
            assert len(o)==42 and len(off)==42
            hit='';entry=''
            if off[-1]>=0:
                entry=397-int(off[-1])
                assert entry+39>=356
                np.testing.assert_array_equal(off,np.maximum(-1,np.arange(356,398)-entry))
                for t in range(entry+40,398):
                    if norm(o[t-357])>1. and norm(o[t-356])>2.:
                        hit=t;break
            flags=scores(*(z[k][i,:,j] for k in ('q','v','feet')))
            ok=np.logical_and.reduce(list(flags.values()));assert len(ok)==150
            ident=hashlib.sha256(o.tobytes()+off.tobytes()+b''.join(z[k][i,:,j].tobytes() for k in ('q','v','feet'))).hexdigest()
            table.append(dict(stage=name,arm=key,world=w,entry=entry,hit_by397=hit,rate396=norm(o[-2]),rate397=norm(o[-1]),
                confirmed=int(bool(hit) and norm(o[-1])>=norm(o[-2])),stable=int(ok.sum()),same_as=seen.get(ident,''),digest=ident))
            seen.setdefault(ident,f'{name}/{key}/{w}')
        i+=1
assert len(table)==216 and i==24
common.emit('additional',table)
a=[r for r in table if not r['same_as']]
for w in sorted({r['world'] for r in a}):
    q=[r for r in a if r['world']==w]
    print(w,len(q),sum(bool(r['entry']) for r in q),sum(r['stable']==150 for r in q),sum(bool(r['hit_by397']) for r in q),
          sum(r['confirmed'] for r in q),sum(r['confirmed'] and r['stable']==150 for r in q))
