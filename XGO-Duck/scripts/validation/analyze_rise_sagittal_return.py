"""Align observed and actual tilt, support, sent targets and joint responses before scoring."""
from screen_rise_sagittal_return import *
z=arrays(prior/'batch.npz',config['sources']['records/reports/rise-early-spin/batch.npz'])
roles=read(prior/'sources.json')['order']
loads={(r['role'],int(r['world']),int(r['k'])):r for r in rows(prior/'alignment.csv')}
records=[];events=[];gains=[]
for r in rows(prior/'alerts.csv'):
    role=r['role'];w=int(r['world']);e=int(r['entry']) if r['entry'] else None
    if not e:continue
    i=roles.index(role);j=z['worlds'][i].tolist().index(w)
    def buf(k):return z[k][i,:,j].astype(float)
    o=buf('obs');q=buf('qpos');v=buf('qvel');u=buf('prev');a=buf('target')
    pitch,side=axes(o);rot=q[:,3:7];s,x,y,b=rot.T
    up=np.column_stack([2*(x*b-s*y),2*(y*b+s*x),1-2*(x*x+y*y)])
    np.testing.assert_allclose(norm(up),1.,atol=2e-5)
    raw_pitch,raw_side=axes(np.column_stack([o[:,:3],-up]))
    tilt=np.degrees(np.arccos(np.clip(-o[:,5]/norm(o[:,3:6]),-1,1)))
    def confirm(condition):
        return next((t for t in range(e+22,401) if condition[t-332:t-329].all()),'')
    hit=warn(o,330,e);meta=dict(role=role,world=w,entry=e)
    first=None
    for k in range(e,411):
        n=k-330;l=loads[role,w,k];left=float(l['left']);right=float(l['right'])
        assert abs(float(l['tilt'])-tilt[n])<.002
        if hit and hit<=k<min(hit+5,401) and pitch[n-1:n+1].min()>=10 and min(left,right)>=.1 and a[n,13]>u[n,13]+2e-5:
            if not first:first=k
        row=dict(**meta,k=k,age=k-e,pitch=pitch[n],side=side[n],tilt=tilt[n],true_pitch=raw_pitch[n],
              true_side=raw_side[n],gyro_y=o[n,1],gyro_z=o[n,2],actual_y=v[n,4],actual_z=v[n,5],
              speed=norm(v[n,3:6]),left=left,right=right,head=l['head'],warn=int(hit==k))
        for h in [0,2,4,9,11,13]:
            name=common.cfg['names'][h]
            for suffix,val in zip(('target','change','position','sensed','speed'),
                  (a[n,h],a[n,h]-u[n,h],q[n,h+7],o[n,h+6]+common.cfg['home'][h],v[n,h+6])):
                row[name+'_'+suffix]=val
        records.append(row)
    events.append(dict(**meta,stable=int(r['stable']),forward3=confirm(pitch>=10),side3=confirm(abs(side)>=10),
        total3=confirm(tilt>15),hit=hit,positive=first or ''))
common.emit('axes',records);common.emit('events',events)
h=rows(out/'history.csv')
covered=[w for w in (297,439,677) if sum(bool(t['positive']) and t['stable']<150 and t['role'] in roles[:2] and t['world']==w for t in events)==2]
n=sum(bool(t['hit']) and t['stable']=='150' for t in h)
result=dict(covered=covered,history_pass_alerts=n,history_pass=sum(t['stable']=='150' for t in h),historical=len(h),
    eligible=len(covered)>=2 and n==0 and not any(t['hit'] and t['stable']==150 for t in events))
file=out/'screen.json'
if '--write' in sys.argv:file.write_bytes((json.dumps(result,indent=2)+'\n').encode())
assert read(file)==result
print(result)
