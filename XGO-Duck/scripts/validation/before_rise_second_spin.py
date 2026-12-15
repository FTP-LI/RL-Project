"""Check the 40 measured paths on the common action clock of the earlier 896-world test."""
from screen_rise_second_spin import *
batch=out.parent/'rise-knee-batch'
def rows(name):
    with (batch/(name+'.csv')).open() as f:return list(csv.DictReader(f))
with np.load(batch/'conditions.npz') as z:
    masks=z['flags'];arms=z['arms'].tolist()
records=rows('loads');timeline=[];table=[]
worlds={(r['role'],int(r['world'])):r for r in rows('worlds')}
motion={(r['role'],int(r['world']),int(r['k'])):r for r in rows('motion')}
def warnings(seq,name):
    current=0;begins=[]
    for t in seq:
        current=current+1 if float(t[name])>1 else 0
        if current==2:begins.append(int(t['k']))
    return begins
for j,role in enumerate(arms):
    ids=sorted({int(r['world']) for r in records if r['role']==role})
    assert len(ids)==10
    for wid in ids:
        group=[r for r in records if r['role']==role and int(r['world'])==wid]
        assert [int(r['k']) for r in group]==list(range(330,431))
        entry=group[0]['entry'];assert all(x['entry']==entry for x in group)
        logged=[r for r in group if entry and int(entry)<=int(r['k'])<=400]
        dates=warnings(logged,'observed_speed');truth=warnings(logged,'body_speed')
        second=dates[1] if len(dates)>1 else ''
        row=group[second-330] if second else None
        tags=dict(role=role,world=wid)
        bad=masks[j,-150:,wid]
        trial=worlds[role,wid]
        assert int(trial['terminal'])==int(not bad.any())
        table.append(dict(**tags,fixed=trial['fixed'],entry=entry,first=dates[0] if dates else '',second=second,
           real_second=truth[1] if len(truth)>1 else '',age=row['gyro_lag'] if row else '',
           left=row['left_bw'] if row else '',right=row['right_bw'] if row else '',
           observed=row['observed_speed'] if row else '',speed=row['body_speed'] if row else '',
           lead_ms=(401-second)*20 if second else '',start_failed=int(bad[0]),stable=int((bad==0).sum()),complete=trial['complete']))
        for x in group:
            k=int(x['k'])
            if not 350<=k<=410:continue
            step=motion.get((role,wid,k))
            if step is None:
                assert not entry and wid in (235,836)
            else:assert abs(float(step['speed_rad_s'])-float(x['body_speed']))<2e-5
            timeline.append(dict(**tags,k=k,entry=entry,signal=int(k==second),observed=x['observed_speed'],
                 actual=x['body_speed'],tilt=step['tilt_deg'] if step else '',age=x['gyro_lag'],wx=x['body_x'],wy=x['body_y'],wz=x['body_z'],
                 left=x['left_bw'],right=x['right_bw'],joint_target=x['left_target'],
                 right_target=x['right_target'],head=x['head_contact'],passed=step['stable'] if step else ''))
assert len(table)==40 and len(timeline)==2440
common.emit('early',table);common.emit('before',timeline)
print('Verified 40 measured paths, 2440 registered control times, second warning on',sum(bool(r['second']) for r in table))
