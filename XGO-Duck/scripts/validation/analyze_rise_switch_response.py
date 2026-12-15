"""Substep timing audit. Separate solved contacts from refreshed decision-time values."""
from recount_rise_switch_response import emit,sub,roles,data,np,meta,ticks
def rms(v):return np.sqrt(np.sum(v.astype(float)**2,axis=-1))
timing=[];keyframes=[]
for h,w in enumerate((677,346)):
    world=meta['worlds'].index(w)
    for j,role in enumerate(roles):
        for i in range(120):
            step=int(ticks[i//5])
            keyframes.append(dict(world=w,role=role,k=step,ms=4*(i%5),
              left=sub['load'][j,i,h,1],right=sub['load'][j,i,h,2],head=sub['load'][j,i,h,0],
              speed=rms(sub['v'][j,i,h,3:6]),next_speed=rms(sub['after_v'][j,i,h,3:6]),
              left_knee=sub['q'][j,i,h,10],left_knee_rate=sub['v'][j,i,h,9],
              left_knee_torque=sub['actuator'][j,i,h,3],left_knee_constraint=sub['constraint'][j,i,h,3],
              left_knee_after_rate=sub['after_v'][j,i,h,9],gain=data['gain'][j,step-349,world] if data['used'][j,step-349,world] else 0))
    for a,b in [(0,5),(1,4),(2,3),(1,2),(4,3)]:
        entry=dict(world=w,first=roles[a],second=roles[b])
        for field,threshold in [('ctrl',1e-4),('load',.01),('actuator',.01),('after_q',.001),('after_v',.05)]:
            delta=abs(sub[field][a,:65,h].astype(float)-sub[field][b,:65,h])
            if field=='after_q':delta=delta[:,7:]
            if field=='after_v':delta=delta[:,6:]
            sel=np.flatnonzero(delta.max(-1)>threshold)
            entry[field+'_step_ms']=4*int(sel[0]) if len(sel) else ''
            entry[field+'_index']=int(delta[sel[0]].argmax()) if len(sel) else ''
            entry[field+'_gap']=delta[sel[0]].max() if len(sel) else ''
        timing.append(entry)
emit('events.csv',timing);emit('solved.csv',keyframes)
print('Checked',len(timing),'pair comparisons and',len(keyframes),'4ms records')
