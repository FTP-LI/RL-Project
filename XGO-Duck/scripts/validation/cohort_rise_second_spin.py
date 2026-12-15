"""Separate the focal replay from nine other live controllers. No extra commands are issued."""
from screen_rise_second_spin import *
def cohort(folder=raw,export=False):
    packet=read(folder/('results.json' if (folder/'results.json').exists() else 'progress.json'))
    assert packet['worlds']==[167,223,235,297,346,352,439,465,677,836]
    rows=[]
    for key,arm in packet['arms'].items():
        x=arrays(folder/(key+'.npz'),arm['sha256'])
        end=arrays(folder/(key+'-550.npz'),arm['tail'])
        np.testing.assert_array_equal(x['k'],np.arange(356,550))
        np.testing.assert_array_equal(end['ticks'],np.repeat(np.arange(356,426),5))
        # Store only the columns used in this test. Preserve 0..69 indices for exact clock alignment.
        rows.append(dict(obs=x['obs'][:70,:,:10],last=x['prev'][:70,:,3],left=end['solved_left'],
                 offset=x['offset'][:70],head=x['head'][:70]))
    data={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    if export:
        f=out/'cohort.npz'
        np.savez_compressed(f,**data)
        (out/'cohort.json').write_bytes((json.dumps(dict(sha=sha(f),raw=sha(folder/'results.json'),
               arms=list(packet['arms']),worlds=packet['worlds']),indent=2)+'\n').encode())
    return packet['worlds'],list(packet['arms']),data
def scan(worlds,arms,z):
    items=[]
    for j,key in enumerate(arms):
        for i,w in enumerate(worlds):
            entry=z['offset'][j,45,i]
            row,_=measure('ABAB',key,w,z['obs'][j,:,i],z['last'][j,:,i],z['left'][j,:,i])
            items.append(dict(**row,controller_active_at_401=int(entry>=0),head_at_401=int(z['head'][j,45,i])))
    return items
def check():
    if '--export' in sys.argv:cohort(export=True)
    link=read(out/'cohort.json');m=read(out/'receipt.json')
    z=arrays(out/'cohort.npz',link['sha']);focal=arrays(out/'677.npz',m['trace'])
    assert all(np.isfinite(a).all() for a in z.values()) and z['left'].shape==(8,350,10)
    assert link['worlds']==m['worlds'] and link['arms']==list(m['arms'])
    order=[f'{i}-{role}' for i in (1,2) for role in m['order']]
    loc=m['worlds'].index(677)
    for j,key in enumerate(link['arms']):
        i=order.index(key)
        np.testing.assert_array_equal(z['left'][j,:,loc],focal['sub'][i,:,83])
        np.testing.assert_array_equal(z['obs'][j,:,loc],focal['obs'][i,:70,:10])
        np.testing.assert_array_equal(z['last'][j,:,loc],focal['prev'][i,:70,3])
    detail=scan(link['worlds'],link['arms'],z)
    common.emit('cohort',detail)
    summary=[]
    for world in link['worlds']:
        part=[x for x in detail if x['world']==world]
        summary.append(dict(world=world,live_at_401=sum(a['controller_active_at_401'] for a in part),
            repeat=sum(bool(a['second']) for a in part),long=sum(a['kind']=='long' for a in part),
            brief=sum(a['kind']=='brief' for a in part),none=sum(a['kind']=='none' for a in part),
            ongoing=sum(a['kind']=='ongoing' for a in part),trigger=sum(a['trigger'] for a in part),
            early=sum(a['early'] for a in part),false_alarm=sum(a['false_alarm'] for a in part),miss=sum(a['miss'] for a in part)))
    common.emit('worlds',summary)
    print('Verified 80 archived control records and 28000 left contact readings')
if __name__=='__main__':check()
