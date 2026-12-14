"""Compare world 677 under two timers which both handed over at step 353."""
import csv, io, json, sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-knee-clock'
folders=[out.parent/'rise-support-delay',out]
roles=['support-delay','knee-clock']
def read(path):return json.loads(path.read_bytes())
def rows(path):return list(csv.DictReader(path.read_text(encoding='utf8').splitlines()))
def check(path,data):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    if '--write' in sys.argv:path.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert path.read_text(encoding='utf8')==buf.getvalue()
for key in ('physical','controller','memory'):
    assert len({read(f/'comparison.json')[key] for f in folders})==1
names=read(base/'records/experiments/rise-knee-clock/parameters.json')['walking']['joint_names']
path=out/'same-entry.npz'
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import verified,window,motor
    data=[]
    for folder,role in zip(folders,roles):
        node=read(base/'project.json')['goal_execution'][folder.name.replace('-','_')]
        src=verified(base/node['collection'],node['collection_sha256'])
        branch=read(src)['branches'][role]
        states=window(src.parent/role,branch,176,430)
        command,_=motor(src.parent/role,branch)
        x={k:states[k][:,677] for k in ('qpos','angular_velocity','original_feet','head_contact')}
        x['sent']=command[75:331,677]
        data.append(x)
    np.savez_compressed(path,**{k:np.stack([r[k] for r in data]) for k in data[0]})
with np.load(path) as z:d=dict(z)
assert d['sent'].shape==(2,256,14)
np.testing.assert_array_equal(*d['sent'][:,0])
for i,(folder,role) in enumerate(zip(folders,roles)):
    row,=[r for r in rows(folder/'handoff.csv') if r['role']==role and int(r['world'])==677]
    assert int(row['eligible'])==350 and int(row['entry'])==353
    with np.load(folder/'excerpt.npz') as z:
        j=z['worlds'].tolist().index(677)
        np.testing.assert_array_equal(z['qpos'][z['roles'].tolist().index(role),75:330,j],d['qpos'][i])
    motion=[r for r in rows(folder/'motion.csv') if r['role']==role and int(r['world'])==677 and 176<=int(r['k'])<=430]
    np.testing.assert_allclose(np.linalg.norm(d['angular_velocity'][i],axis=1),[float(x['speed_rad_s']) for x in motion],rtol=1e-6)
    for name,a in [('head',d['head_contact'][i]),('left',d['original_feet'][i,:,0]),('right',d['original_feet'][i,:,1])]:
        np.testing.assert_array_equal(a,[int(row[name]) for row in motion])
records=[]
for t,k in enumerate(range(176,431)):
    cmd=np.abs(np.diff(d['sent'][:,t+1].astype(float),axis=0))[0]
    joint=np.abs(np.diff(d['qpos'][:,t,7:].astype(float),axis=0))[0]
    rates=np.linalg.norm(d['angular_velocity'][:,t].astype(float),axis=1)
    r=dict(k=k,target_joint=names[cmd.argmax()] if cmd.max() else '',target_delta=cmd.max(),
           measured_joint=names[joint.argmax()],angle_delta=joint.max(),speed_delta=abs(rates[0]-rates[1]))
    for i,label in enumerate(['load','knee']):
        r[label+'_speed']=rates[i]
        r[label+'_head']=int(d['head_contact'][i,t])
        r[label+'_left']=int(d['original_feet'][i,t,0])
        r[label+'_right']=int(d['original_feet'][i,t,1])
        r[label+'_angle']=d['qpos'][i,t,10]
    records.append(r)
check(out/'same-entry.csv',records)
for field,threshold in [('target_delta',0),('angle_delta',.001),('speed_delta',.01),('speed_delta',.5)]:
    print(field,threshold,next((x['k'] for x in records if x[field]>threshold),None))
for field in ('head','left','right'):
    print(field,next((x['k'] for x in records if x['load_'+field]!=x['knee_'+field]),None))
print('Verified',len(records),'states under equal handoff time, including both step-401 speeds')
