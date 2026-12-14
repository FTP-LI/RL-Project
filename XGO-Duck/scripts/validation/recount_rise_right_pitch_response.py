"""Check restores, exact one-action contrasts and world-axis angular rates."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from preview_rise_right_pitch_response import out,emit,rate,room,support
raw=out.parents[1]/'evaluations'/out.name
packet=out/'states.npz'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
states=['q','v','prev','loads','head','feet','obs']
controls=['target','received','proposed','policy','motor']
receipt=out/'receipt.json'
if '--export' in sys.argv:
    m=read(raw/'results.json')
    info={}
    def copy(src,h,name):
        assert sha(src)==h
        with np.load(src) as z:
            for k in states+controls:info[name+'_'+k]=z[k]
            info[name+'_k']=z['k']
    for a in m['starts']:copy(raw/f"prefix-{a['n']}.npz",a['sha256'],f"p{a['n']}")
    for r,b in m['scenes'].items():copy(raw/(r+'.npz'),b['sha256'],r)
    np.savez_compressed(packet,**info)
    m['packet_hash']=sha(packet)
    receipt.write_text(json.dumps(m,indent=2)+'\n',encoding='utf8',newline='\n')
m=read(receipt)
assert m['packet_hash']==sha(packet) and m['seed']==1257 and not m['hardware_io'] and not m['learning_updates']
ref=out.parent/'rise-pitch-fork'
original=read(ref/'receipt.json')
assert m['snapshot']==original['snapshot'] and m['worlds']==original['worlds']
assert sha(ref/'states.npz')==original['packet_hash']
assert [a['n'] for a in m['starts']]==[1,2,3,4]
assert m['elapsed_controls']==4*67+10*len(m['scenes']) and m['physics_steps']==5*m['elapsed_controls']
i=m['worlds'].index(297)
with np.load(packet) as z:data=dict(z)
with np.load(ref/'states.npz') as z:
    initial={name:z[name][2,0] for name in states+['target','received','proposed','policy']}
    limits=z['limits']
def get(r):return {a:data[r+'_'+a] for a in states+controls+['k']}
def validate(f,first,n):
    np.testing.assert_array_equal(f['k'],np.arange(first,first+n))
    for a in states+controls:assert np.isfinite(f[a]).all() and f[a].shape[1]==10
    np.testing.assert_allclose(f['target'],f['received'],rtol=0,atol=2e-5)
    np.testing.assert_allclose(f['prev'][1:],f['received'][:len(f['prev'])-1],rtol=0,atol=2e-5)
    assert abs(f['target']-f['prev'][:n]).max()<=.040002
    assert ((f['target']>=limits[:,0]-2e-6)&(f['target']<=limits[:,1]+2e-6)).all()
def row(f,t):
    a,b,c,d=f['q'][t,i,3:7].astype(float)
    norm=a*a+b*b+c*c+d*d
    assert abs(norm-1)<3e-6
    up=np.array([2*(b*d-a*c),2*(c*d+a*b),a*a-b*b-c*c+d*d])/norm
    vel=f['v'][t,i,3:6].astype(float)
    return dict(yaw=float(up@vel),speed=float(np.linalg.norm(vel)),horizontal=float(np.linalg.norm(np.cross(up,vel))),
        angle=float(f['q'][t,i,18]),hip_rate=float(f['v'][t,i,17]),head=int(f['head'][t,i]),
        left_bw=f['loads'][t,i,1],right_bw=f['loads'][t,i,2],head_bw=f['loads'][t,i,0],
        tilt=float(np.degrees(np.arccos(np.clip(up[2],-1,1)))))
triggers={e['tag']:e for e in m['triggers']}
found=set();seen=set();starts=[];rows=[];contrasts=[]
for p in m['starts']:
    n=p['n'];f=get(f'p{n}')
    validate(f,349,67)
    for a in initial:np.testing.assert_array_equal(f[a][0],initial[a])
    assert np.argwhere(f['target']!=f['proposed']).tolist()==[[0,i,2]]
    armed=False;phase=0
    for k in range(385,416):
        j=k-349
        estimate=rate(f['obs'][j,i])
        armed|=estimate>1
        if phase==2 or not armed or estimate>=(-.6,-1.6)[phase] or not support(f['head'][j,i],f['loads'][j,i]):continue
        phase+=1
        tag=f'p{n}-s{phase}';found.add(tag)
        e=triggers[tag]
        assert e['k']==k and abs(e['estimate']-estimate)<1e-7
        assert e['proof']['physical']['counters']==[k,5*k]
        old=float(f['prev'][j,i,11]);cmd=float(f['target'][j,i,11])
        minus,plus=room(old,cmd,limits[11].astype('f4'))
        eligible=['a','b']+(['minus'] if minus>=.02 else [])+(['plus'] if plus>=.02 else [])
        assert sorted(eligible)==sorted(e['arms'])
        starts.append(dict(tag=tag,k=k,estimate=estimate,old=old,normal=cmd,minus_room=minus,plus_room=plus,
             minus=int(minus>=.02),plus=int(plus>=.02),**row(f,j)))
        trials={}
        for arm in eligible:
            name=tag+'-'+arm;seen.add(name)
            b=m['scenes'][name]
            assert b['proof']==e['proof'] and b['motion']==e['motion']
            z=get(name);validate(z,k,10)
            for a in states+['proposed','policy']:np.testing.assert_array_equal(z[a][0],f[a][j])
            sign={'a':0,'b':0,'minus':-1,'plus':1}[arm]
            assert np.argwhere(z['target']!=z['proposed']).tolist()==([[0,i,11]] if sign else [])
            assert abs(float(z['received'][0,i,11])-cmd-.02*sign)<2e-6
            trials[arm]=[]
            for t in range(11):
                rr=row(z,t)
                trials[arm].append(rr)
                rows.append(dict(tag=tag,arm=arm,k=k+t,ms=t*20,received=z['received'][t,i,11] if t<10 else '',**rr))
        for arm in eligible[2:]:
            for t in [1,3,5,10]:
                left,right,target=[trials[r][t] for r in ['a','b',arm]]
                a,b,c=[abs(x['yaw']) for x in (left,right,target)]
                # Positive margins mean slower than BOTH baselines, beyond their observed spread.
                margin=min(a,b)-c-abs(a-b)
                opposite=c-max(a,b)-abs(a-b)
                contrasts.append(dict(tag=tag,phase=phase,arm=arm,k=k,ms=t*20,a=a,b=b,trial=c,margin=margin,
                    result='slower' if margin>0 else 'faster' if opposite>0 else 'overlap',
                    speed_delta=target['speed']-(left['speed']+right['speed'])/2,
                    angle_delta=target['angle']-(left['angle']+right['angle'])/2,head=target['head'],
                    left_bw=target['left_bw'],right_bw=target['right_bw']))
    assert phase==p['count']
assert found==set(triggers) and seen==set(m['scenes'])
emit('starts.csv',starts);emit('motion.csv',rows);emit('paired.csv',contrasts)
totals=[]
for phase in (1,2):
    for arm in ('minus','plus'):
        for ms in (20,60,100,200):
            cases=[r for r in contrasts if (r['phase'],r['arm'],r['ms'])==(phase,arm,ms)]
            counts={k:sum(r['result']==k for r in cases) for k in ('slower','faster','overlap')}
            totals.append(dict(phase=phase,arm=arm,ms=ms,n=len(cases),**counts,consistent=int(len(cases)>=3 and counts['slower']==len(cases))))
emit('summary.csv',totals)
print('Verified',len(found),'trigger snapshots,',len(seen),'same-state trials and',len(rows),'frames')
