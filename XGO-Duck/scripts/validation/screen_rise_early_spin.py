"""Check the locked two-reading rule across archived local replays; no world ID enters the detector."""
from analyze_rise_early_spin import *
from verify_rise_spin_steps import scores
import hashlib
common.out=out
folders="""ankle-ninth contact-pair early-pair entry-ankle knee-brake-probe knee-feedback knee-phase left-knee-blend
load-timing neck-hold neck-tick patch-pair pivot-contact second-knee wait-pair wait-third wait-transfer
spin-steps spin-order second-spin""".split()
def main():
    table=[];seen={};audit=[]
    for name in folders:
        folder=out.parent/('rise-'+name);m=read(folder/'receipt.json')
        for tag,h in sorted(m.get('traces',{'677':m.get('trace')}).items()):
            z=arrays(folder/(tag+'.npz'),h)
            if 'traces' in m:
                roles=m['snapshots'][tag].get('order',m.get('order'))
                keys=[tag+'-'+a for a in roles]
                assert keys==[key for key in m['arms'] if key.startswith(tag+'-')]
            else:keys=[f'{i}-{role}' for i in (1,2) for role in m['order']]
            assert len(keys)==len(z['q'])
            for j,key in enumerate(keys):
                ar=m['arms'][key];start=ar['first'];entry=ar['entry'];s=401-start
                assert ar['last']==549 and len(z['q'][j])==s+150 and start<=entry+39
                obs=z['obs'][j]
                if 'offset' in z:assert z['offset'][j,s-1]==400-entry,(name,key)
                # For late-start clips, only the pair preceding age 40 is needed.
                first=entry+39-start;hit=''
                for i in range(first+1,s):
                    if norm(obs[i-1,:3].astype(float))>1 and norm(obs[i,:3].astype(float))>2:
                        hit=start+i;break
                if start<=entry+1:assert hit==alarms(obs,start,entry)[1]
                verdict=scores(*(z[k][j,s:] for k in ('q','v','feet')))
                good=np.logical_and.reduce(list(verdict.values()));assert len(good)==150
                # Match on the entire eligible sensor interval AND the resulting scored states.
                digest=hashlib.sha256(obs[first:s,:3].tobytes()+b''.join(z[k][j,s:].tobytes() for k in ('q','v','feet'))).hexdigest()
                w=int(tag.split('-')[0])
                if w==677:
                    v=norm(z['v'][j,:,3:6].astype(float));rates=norm(obs[:,:3].astype(float))
                    t=395-start
                    audit.append(dict(source=folder.name,arm=key,entry=entry,hit=hit,stable=int(good.sum()),
                        actual_peak_k=391+int(np.argmax(v[t-4:t+6])),rate395=v[t],rate396=v[t+1],rate401=v[t+6],
                        falling=int(v[t+1]<v[t]),delayed_fall=int(rates[t+2]<rates[t+1]),
                        pitch394=float(obs[t-1,1]),pitch395=float(obs[t,1]),lag=int(z['ages'][j,t,0]) if 'ages' in z else ''))
                table.append(dict(source=folder.name,arm=key,world=w,entry=entry,first=start,
                    hit=hit,rising397=int(bool(hit) and hit<=397 and norm(obs[s-4,:3].astype(float))>=norm(obs[s-5,:3].astype(float))),age=hit-entry if hit else '',peak=max(norm(obs[first+1:s,:3].astype(float)),default=''),
                    stable=int(good.sum()),same_as=seen.get(digest,''),digest=digest))
                seen.setdefault(digest,folder.name+'/'+key)
    common.emit('replays',table);common.emit('timing',audit)
    a=[t for t in table if not t['same_as']]
    print('records',len(table),'distinct',len(a))
    for w in sorted({t['world'] for t in a}):
        data=[r for r in a if r['world']==w]
        print(w,'all, alerts, pass, pass with alert',len(data),sum(bool(r['hit']) for r in data),sum(r['stable']==150 for r in data),
              sum(bool(r['hit']) and r['stable']==150 for r in data))
if __name__=='__main__':main()
