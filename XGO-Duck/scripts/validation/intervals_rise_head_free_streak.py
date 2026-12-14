"""Compare the real head-contact bit at each decision with solved load between reads."""
import sys,json,numpy as np,csv,hashlib
from pathlib import Path
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-head-free-streak'
def read(f):
    with (out/f).open() as h:return list(csv.DictReader(h))
def check(file,items):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n');wr.writeheader();wr.writerows(items)
    assert read(file)==[{k:('' if v is None else str(v)) for k,v in r.items()} for r in items]
with np.load(out/'handoff-traces.npz') as z:d=dict(z)
roles=d['roles'].tolist();ids=d['worlds'].tolist()
gate={(x['role'],int(x['world']),int(x['k'])):x for x in read('gate.csv')}
dest=out/'intervals.npz'
if '--extract' in sys.argv:
    node=json.loads((base/'project.json').read_bytes())['goal_execution']['rise_head_free_streak']
    f=base/node['collection']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==node['collection_sha256']
    meta=json.loads(f.read_bytes());data=[]
    for i,role in enumerate(roles):
        file=f.parent/role/'substeps.npz'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['branches'][role]['substeps']
        with np.load(file) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            data.append(dict(q=z['post_qpos'][:,:, :7],v=z['post_qvel'][:,:,3:6],bw=z['post_bw'][:,:,1:],
                joints=z['post_qpos'][:,[ids.index(w) for w in [297,439,677]],7:]))
    np.savez_compressed(dest,**{k:np.stack([x[k] for x in data]) for k in data[0]})
with np.load(dest) as z:sol=dict(z)
assert sol['bw'].shape==(3,440,10,3)
np.testing.assert_array_equal(sol['q'][:,4::5],d['q'][:,1:,:,:7])
np.testing.assert_array_equal(sol['v'][:,4::5],d['v'][:,1:,:,3:6])
for j,w in enumerate([297,439,677]):np.testing.assert_array_equal(sol['joints'][:,4::5,j],d['q'][:,1:,ids.index(w),7:])
ticks=[];summary=[]
for row in read('timing.csv'):
    if row['first']=='':continue
    k=int(row['first']);r=row['role'];w=int(row['world']);i=roles.index(r);j=ids.index(w)
    packet=[gate[r,w,t] for t in range(k,k+4)]
    t=(k-342)*5;head=sol['bw'][i,t:t+15,j,0]
    assert len(head)==15 and (head>=0).all()
    entry=int(row['entry']) if row['entry'] else None
    def rd(x):return round(float(x),7)
    bits=''.join(v['contact'] for v in packet)
    assert bits[0]=='0'
    for m,x in enumerate(head):
        y=m+1
        ticks.append(dict(role=r,world=w,first=k,ms=4*y,load=rd(x),decision_head=bits[y//5] if y%5==0 else ''))
    frame=dict(role=r,world=w,first=k,entry=entry,bits=bits,positive40=int((head[:10]>0).sum()),peak40=rd(head[:10].max()),
        first_ms=(int(np.argmax(head>0))+1)*4 if np.any(head>0) else None,positive60=int((head>0).sum()),passed=row['passed'])
    if entry and entry>=344:
        y=(entry-342)*5
        f=sol['bw'][i,y-10:y,j,0]
        frame.update(last3=''.join(gate[r,w,t]['contact'] for t in range(entry-2,entry+1)),prior_positive=int((f>0).sum()),prior_peak=rd(f.max()))
        if i==2:assert frame['last3']=='000'
    else:frame.update(last3='',prior_positive='',prior_peak='')
    summary.append(frame)
check('intervals.csv',summary);check('head.csv',ticks)
print('Verified',len(summary),'first decisions and',len(ticks),'solver ticks from',sol['bw'].shape[:3])
for r in roles:
    rows=[a for a in summary if a['role']==r and a['bits'][:3]=='000']
    print(r,len(rows),'with three clear samples,',sum(a['positive40']>0 for a in rows),'with positive head load between them')
# One failed decision among 150 in the second reference, from the raw measured trajectory.
if 'selected-repeat' in roles:
    i=roles.index('selected-repeat');j=ids.index(297)
    trace=[]
    with np.load(out/'conditions.npz') as z:
        broken=np.flatnonzero(z['flags'][i,300:450,297])
        assert list(broken)==[27] and int(z['flags'][i,327,297])==2
    for n in range((425-342)*5,(430-342)*5):
        speed=np.linalg.norm(sol['v'][i,n,j].astype(float))
        t=(n+1)*4-(428-342)*20
        b=sol['bw'][i,n,j]
        trace.append(dict(ms=t,k=342+(n+1)//5 if (n+1)%5==0 else '',speed=round(float(speed),7),
            local_z=round(float(sol['v'][i,n,j,2]),7),head=rd(b[0]),left=rd(b[1]),right=rd(b[2])))
    check('speed-428.csv',trace)
    print('297 second reference',[(r['ms'],r['speed']) for r in trace if r['speed']>1])
