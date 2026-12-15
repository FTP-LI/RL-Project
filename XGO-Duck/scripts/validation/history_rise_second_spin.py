"""A separate 20ms historical check. Never infer 4ms duration from controller flags."""
from screen_rise_second_spin import *
import hashlib
folders="""ankle-ninth contact-pair early-pair entry-ankle knee-brake-probe knee-feedback knee-phase left-knee-blend
load-timing neck-hold neck-tick patch-pair pivot-contact second-knee wait-pair wait-third wait-transfer""".split()
rows=[];seen={}
for name in folders:
    folder=out.parent/('rise-'+name)
    receipt=read(folder/'receipt.json')
    d=arrays(folder/'677.npz',receipt['traces']['677'])
    roles=receipt['snapshots']['677'].get('order',receipt.get('order'))
    assert roles==[key[4:] for key in receipt['arms'] if key.startswith('677-')],(name,roles)
    assert len(roles)==len(d['q'])
    for j,role in enumerate(roles):
        arm=receipt['arms']['677-'+role];origin=arm['first'];assert arm['last']==549 and len(d['q'][j])==551-origin
        assert origin<=400 and d['obs'][j].shape==(551-origin,61)
        idx=np.arange(400,426)-origin
        obs=d['obs'][j,idx].astype(float);last=d['prev'][j,idx,3].astype(float)
        up=-obs[:,3:6];spin=(up*obs[:,:3]).sum(-1)/norm(up)
        # Pad unused time slots so the same detector sees observations 400..425.
        starts,flags=labels(*(np.pad(x,(44,0)) for x in [spin,obs[:,9]+home[3],last]))
        k=356+starts[1] if len(starts)>1 else None
        feet=d['feet'][j,401-origin:,0].astype(bool);assert len(feet)==150
        lost=np.flatnonzero(~feet)+401
        a=np.flatnonzero(~feet[:25])+401
        trigger=any(flags)
        ident=hashlib.sha256(d['q'][j,401-origin:].tobytes()+d['v'][j,401-origin:].tobytes()+obs.tobytes()+last.tobytes()).hexdigest()
        key=folder.name+'/'+role
        gap=obs[k-400,9]+home[3]-last[k-400] if k else ''
        if k:assert trigger==(gap>=.24)
        rows.append(dict(source=folder.name,arm=role,second=k or '',gap=gap,trigger=int(trigger),
                off25=len(a),off150=len(lost),first=int(lost[0]) if len(lost) else '',
                before=int(bool(trigger and len(a) and k<a[0])),clear=int(bool(trigger and not len(a))),
                same_as=seen.get(ident,''),state_sha256=ident))
        seen.setdefault(ident,key)
common.emit('history',rows)
unique=[r for r in rows if not r['same_as']]
print('Verified',len(rows),'historical entries and',len(unique),'distinct 20ms traces')
for key in ['trigger','before','clear','off25','off150']:
    print(key,sum(bool(r[key]) for r in unique))
