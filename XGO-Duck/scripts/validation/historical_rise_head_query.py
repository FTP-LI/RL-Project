"""Check candidate knee phases against earlier entries, including successful counterexamples."""
from recount_rise_head_query import np,read_csv,emit,json,sha,out,load,meta
rows=[]
for stage in ['rise-wait-pair','rise-wait-third','rise-wait-transfer','rise-load-timing']:
    path=out.parent/stage
    info=json.loads((path/'receipt.json').read_bytes())
    summary={(r['tag'],r['arm']):r for r in read_csv(path/'summary.csv')}
    for tag,snap in info['snapshots'].items():
        f=path/(tag+'.npz');assert sha(f)==info['traces'][tag]
        with np.load(f) as z:
            for i,role in enumerate(snap.get('order',info['order'])):
                idx=int(np.flatnonzero(z['offset'][i]==0)[0])
                r=summary[tag,role];entry=idx+snap['clock']
                assert entry==int(r['entry'])
                phase=np.degrees(abs(z['prev'][i,idx,[3,12]].astype(float)).mean())
                measured=np.degrees(abs(z['q'][i,idx,[10,19]].astype(float)).mean())
                rows.append(dict(source=stage,tag=tag,arm=role,clock=snap['clock'],entry=entry,
                    left_target=z['prev'][i,idx,3],right_target=z['prev'][i,idx,12],
                    phase=phase,measured=measured,stable=r['stable']))
emit('historical',rows)
print('Confirmed',len(rows),'historical knee commands and measured angles at actual entry.')
