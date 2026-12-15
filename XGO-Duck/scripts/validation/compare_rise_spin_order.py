"""Audit ABBA vs BAAB without relabeling either actual command or slot."""
from verify_rise_spin_steps import *
import itertools
left=out.parent/'rise-spin-steps';right=out.parent/'rise-spin-order'
common.out=right
def read(folder,file):
    with (folder/(file+'.csv')).open() as f:return list(csv.DictReader(f))
def first(a,offset=401):
    return int(np.flatnonzero(a)[0]+offset) if a.any() else ''
def last(a,offset=401):
    return int(np.flatnonzero(a)[-1]+offset) if a.any() else ''
slots=[];events=[];differences=[]
def getdata(folder):
    r=json.loads((folder/'receipt.json').read_bytes())
    assert r['branch']==m['branch']
    return r,arrays(folder/'677.npz',r['trace'])
prev,historical=getdata(left)
for folder,label in [(left,'ABBA'),(right,'BAAB')]:
    rec,data=getdata(folder)
    for name in ['start_q','start_v','start_policy','start_target','start_prev','start_received','start_obs','start_ages','start_loads']:
        np.testing.assert_array_equal(historical[name],data[name])
    for n,key in enumerate(rec['arms']):
        i=order.index(key);group=1+n//4;slot=1+n%4
        mode='probe' if 'probe' in key else 'baseline'
        assert ('B' if mode=='probe' else 'A')==label[slot-1]
        tr=data['sub'][i]
        flags=scores(data['q'][i],data['v'][i],data['feet'][i])
        good=np.logical_and.reduce(list(flags.values()))[-150:]
        score=next(row for row in read(folder,'scores') if row['arm']==key)
        assert int(score['stable'])==good.sum()
        tags=dict(schedule=label,group=group,slot=slot,mode=mode,arm=key)
        slots.append(dict(**tags,stable=int(good.sum()),first_good=first(good),last_good=last(good),
            first_tilt=first(~flags['tilt'][-150:]),first_height=first(~flags['height'][-150:]),
            first_left=first(~flags['left'][-150:]),first_right=first(~flags['right'][-150:]),
            rate401=score['rate401'],spin401=score['spin401'],tilt_bad=score['tilt'],speed_bad=score['rate']))
        for b in range(35,70):
            q=data['q'][i,b].astype(float);v=data['v'][i,b,3:6].astype(float)
            clock=356+b
            events.append(dict(**tags,k=clock,tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))),
              rate=norm(v),spin=components(q,v),height=q[2],left=data['loads'][i,b,1],right=data['loads'][i,b,2],
              left_contact=int(flags['left'][b]),right_contact=int(flags['right'][b]),
              good=int(good[clock-401]) if clock>=401 else ''))
    for row in read(folder,'crossings'):
        if row['scale']!='1.0' or row['one'][0]!=row['two'][0]:continue
        i=order.index(row['one']);j=order.index(row['two'])
        change=data['sub'][j].astype(float)-data['sub'][i].astype(float)
        load=abs(change[:,83:85]).max(1);omega=norm(change[:,65:68])
        f=np.flatnonzero(load>=.01)[0];w=np.flatnonzero(omega>=.02)[0]
        assert int(row['load_ms'])==(f+1)*4 and int(row['rate_ms'])==(w+1)*4
        differences.append(dict(schedule=label,one=row['one'],two=row['two'],load_ms=row['load_ms'],rate_ms=row['rate_ms'],
            delta_ms=row['lag_ms'],gyro_ms=row['gyro_ms'],target_ms=row['target_1mrad_ms'],
            left_at_load=change[f,83],right_at_load=change[f,84],left164=change[40,83],left208=change[51,83]))
assert len(differences)==8
for name,data in [('slots',slots),('events',events),('comparison',differences)]:common.emit(name,data)
print('Verified',len(slots),'run positions,',len(events),'late readings and',len(differences),'matched onset comparisons')
