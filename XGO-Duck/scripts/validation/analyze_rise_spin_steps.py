"""Compare solved forces, response, feedback and targets on separate clocks."""
from verify_rise_spin_steps import *
from itertools import combinations
s=z['sub'].astype(float)
def first(x,threshold,scale=4): # End time measured from the saved decision
    indices=np.flatnonzero(x>=threshold)
    return int((indices[0]+int(scale==4))*scale) if len(indices) else ''
def step(ms):return 356+(ms-1)//20 if ms!='' else ''
def inner(ms):return 1+((ms-1)%20)//4 if ms!='' else ''
def peak(x):return abs(x).max(-1)
def compare(i,j):
    a=s[j]-s[i]
    def gap(key):return z[key][j,:71].astype(float)-z[key][i,:71].astype(float)
    forces=peak(a[:,83:85]);rates=norm(a[:,65:68]);moments=norm(a[:,88:91])
    ctrl=peak(a[:,145:]);sensed=norm(gap('obs')[:,:3]);request=peak(gap('target'))
    fresh=peak(gap('loads')[:,1:]);samples=norm(gap('v')[:,3:6])
    tags=dict(one=order[i],two=order[j])
    assert (gap('ages')==0).all()
    for scale in [.5,1.,2.]:
        load=first(forces,cfg['load_gap']*scale)
        rate=first(rates,cfg['rate_gap']*scale)
        assert load!='' and rate!=''
        summary.append(dict(**tags,scale=scale,load_ms=load,rate_ms=rate,lag_ms=rate-load,load_k=step(load),
                            load_sub=inner(load),rate_k=step(rate),rate_sub=inner(rate),
                            controller_load_ms=first(fresh,cfg['load_gap']*scale,20),
                            boundary_rate_ms=first(samples,cfg['rate_gap']*scale,20),
                            gyro_ms=first(sensed,cfg['rate_gap']*scale,20),
                            target_1mrad_ms=first(request,.001,20)))
    for r in range(350):
        k=356+r//5
        pairs.append(dict(**tags,k=k,sub=r%5+1,ms=(r+1)*4,load=forces[r],left=a[r,83],right=a[r,84],
                   omega_before=norm(a[r,24:27]),omega=rates[r],torque=ctrl[r],moment=moments[r],
                   acceleration=norm(a[r,128:131]),gyro=sensed[r//5],target=request[r//5],refresh=fresh[r//5]))
    for b in range(71):
        fb.append(dict(**tags,k=b+356,ms=b*20,age=z['ages'][i,b,0],boundary=samples[b],
                       gyro=sensed[b],fresh=fresh[b],target=request[b],joint=common.cfg['names'][np.argmax(abs(gap('target')[b]))]))
summary=[];pairs=[];fb=[];timeline=[];audit=[]
for kind in ['probe','baseline']:
    for i,j in combinations([n for n,key in enumerate(order) if kind in key],2):
        compare(i,j)
for j,key in enumerate(order):
    rate=norm(z['v'][j,:,3:6]);spin=components(z['q'][j],z['v'][j,:,3:6])
    tr=s[j];o=prior['sub'][j%4].astype(float)
    # Compare to the historical replay, even when its later physical response diverged.
    audit.append(dict(arm=key,prior_arm=order[j][2:],first_target=peak(z['received'][j,0]-prior['received'][j%4,0]),
        first_knee_torque=abs(tr[0,157]-o[0,41]),
        last_motor=peak(tr[4,145:]-prior['motor'][j%4,0]),
        refreshed_gap=peak((tr[4::5,82:85]-z['loads'][j,1:71]).reshape(-1)),
        force_error=peak(tr[:,82:85].sum(1)*7.8263068741960105-tr[:,87]),
        rate_at_400=rate[44],yaw_peak_k=int(391+np.argmax(abs(spin[35:47]))),yaw_peak=peak(spin[35:47])))
    for b in range(71):
        timeline.append(dict(arm=key,k=356+b,ms=b*20,rate=rate[b],spin=spin[b],
            gyro=norm(z['obs'][j,b,:3]),age=z['ages'][j,b,0],left=z['loads'][j,b,1],
            right=z['loads'][j,b,2],last_left=tr[b*5-1,83] if b else '',last_right=tr[b*5-1,84] if b else ''))
for name,rows in [('crossings',summary),('solver',pairs),('feedback',fb),('timeline',timeline),('audit',audit)]:
    common.emit(name,rows)
print('Verified',len(summary),'sensitivity tests,',len(pairs),'paired solves and',len(fb),'feedback pairs')
