"""Verify restored boundaries and re-score the measured wait trials offline."""
import hashlib,sys,json,csv,io
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
stage='rise-neck-hold'
raw=base/'records/evaluations'/stage
out=base/'records/reports'/stage
cfg=json.loads((base/'configs/experiments/rise_neck_hold.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,h):
    assert sha(p)==h,p
    with np.load(p) as z:return dict(z)
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
states=['q','v','loads','head','feet','prev','obs','ages']
commands=['first_ready','delay','target','received','policy','offset']
if '--export' in sys.argv:
    meta=json.loads((raw/'results.json').read_bytes())
    src=base/cfg['source_plan']
    assert sha(src)==cfg['sources'][cfg['source_plan']]
    plan=json.loads(src.read_bytes())
    meta['limits']=plan['environment']['joint_limits']
    meta['names']=plan['walking']['joint_names']
    meta['traces']={}
    for tag,snap in meta['snapshots'].items():
        h=meta['worlds'].index(snap['world'])
        source=out.parent/'rise-wait-pair'
        prior=json.loads((source/'receipt.json').read_bytes())
        assert snap==prior['snapshots'][tag]
        before=load(source/(tag+'.npz'),prior['traces'][tag])
        prefix={key:before['pre_'+key] for key in states+commands}
        prefix['k']=np.arange(175,snap['clock'])
        assert np.array_equal(prefix['k'],np.arange(175,176+len(prefix['k'])-1))
        length=snap['clock']-175
        assert length<=len(prefix['k'])
        rows=[]
        for role in meta['order']:
            key=tag+'-'+role
            info=meta['arms'][key]
            packet=load(raw/(key+'.npz'),info['sha256'])
            end=load(raw/(key+'-550.npz'),info['tail'])
            assert np.array_equal(packet['k'],np.arange(snap['clock'],550))
            for field in ('q','v','prev','obs','loads','head','feet','ages'):
                if rows:np.testing.assert_array_equal(packet[field][0],rows[0][field][0])
                packet[field]=np.concatenate((packet[field],end[field][None]))
            np.testing.assert_allclose(packet['target'],packet['received'],atol=2e-5,rtol=0)
            np.testing.assert_allclose(packet['prev'][1:],packet['received'],atol=2e-5,rtol=0)
            assert abs(packet['target']-packet['prev'][:-1]).max()<=.040002
            packet['sub']=end['sub']
            rows.append(packet)
        # Keep the focal trace and the ten initial closed-loop packets. Full controls remain local.
        z={key:np.stack([r[key][:,h] for r in rows]) for key in states+commands}
        for key in ['base_neck','eligible_neck','sub']:z[key]=np.stack([r[key] for r in rows])
        for key in states+commands:z['pre_'+key]=prefix[key][:length]
        for key in states+['received','target','delay','first_ready','policy']:
            z['initial_'+key]=np.stack([r[key][0] for r in rows])
        f=out/(tag+'.npz')
        np.savez_compressed(f,**z)
        meta['traces'][tag]=sha(f)
    (out/'receipt.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
meta=json.loads((out/'receipt.json').read_bytes())
assert not meta['learning_updates'] and not meta['hardware_io'] and meta['seed']==1257
assert meta['order']==cfg['order']==['original-a','alternate-a','alternate-b','original-b']
assert meta['simulated']==896 and len(meta['worlds'])==10 and meta['other_playback']==886
assert len(meta['starts'])==cfg['prefixes']==0 and len(meta['arms'])==len(meta['snapshots'])*4
assert sum(a['last_control']-174 for a in meta['starts'])+sum(a['last']-a['first']+1 for a in meta['arms'].values())==meta['elapsed_controls']<=cfg['max_controls']
assert meta['physics_steps']==5*meta['elapsed_controls']
lo,hi=np.asarray(meta['limits'],np.float32).T
tol=np.deg2rad(2.)
def checkmask(z):
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(z['q'][...,4:6].astype(float)**2).sum(-1),-1,1)))
    speed=np.linalg.norm(z['v'][...,3:6],axis=-1)
    joint=((z['q'][...,7:]>=lo-tol)&(z['q'][...,7:]<=hi+tol)).all(-1)
    return tilt,speed,dict(tilt=tilt<=15,speed=speed<=1,height=abs(z['q'][...,2]-.139158)<=.02,
            left=z['feet'][...,0],right=z['feet'][...,1],joint=joint)
def ready(data):
    o=data['obs']
    norm=np.linalg.norm(o[...,3:6],axis=-1)
    return (~data['head'].astype(bool))&(data['loads'][...,1:].min(-1)>=.10)&(data['q'][...,2]>=.11916)&(norm>0)&(-o[...,5]>=norm*np.cos(np.deg2rad(19)))&(np.linalg.norm(o[...,:3],axis=-1)<=1.)
summary=[];trace=[];checks=[];diffs=[]
for tag,snap in meta['snapshots'].items():
    z=load(out/(tag+'.npz'),meta['traces'][tag])
    assert list(meta['snapshots'])==cfg['tags'] and cfg['wait']==3
    source=out.parent/'rise-wait-pair'
    prior=json.loads((source/'receipt.json').read_bytes())
    assert snap==prior['snapshots'][tag]
    before=load(source/(tag+'.npz'),prior['traces'][tag])
    for key in states+commands:np.testing.assert_array_equal(z['pre_'+key],before['pre_'+key])
    for key in states:np.testing.assert_array_equal(z['initial_'+key],before['initial_'+key])
    np.testing.assert_array_equal(z['initial_received'][0],before['initial_received'][1])
    start=snap['clock'];first=snap['first'];w=snap['world'];loc=meta['worlds'].index(w)
    assert first==start-1 and snap['proof']['physical']['counters']==[start,start*5]
    assert 330<=first<385 and z['q'].shape==(4,551-start,21)
    assert z['pre_q'].shape==(start-175,21)
    pre={key:z['pre_'+key] for key in states+commands}
    assert ready(pre)[-1] and pre['first_ready'][-1]==first and pre['offset'][-1]==-1
    assert np.all(pre['first_ready'][:-1]==-1)
    g=pre['obs'][-3:,3:6].astype(float)
    assert (-g[:,2]<np.linalg.norm(g,axis=1)*np.cos(np.deg2rad(15))).all()
    forces=pre['loads'][-5:,1:]
    low=float(forces.min())
    t,h=np.unravel_index(forces.argmin(),forces.shape)
    assert low==snap['minimum'] and snap['original']==(4 if low>=.4 else 1)
    assert tag==('297-low' if low<.4 else '297-high') if w==297 else tag==str(w)
    for key in states:
        for j in range(4):
            np.testing.assert_array_equal(z['initial_'+key][j],z['initial_'+key][0])
            np.testing.assert_array_equal(z[key][j,0],z['initial_'+key][j,loc])
    for key in ('target','received','delay','policy'):
        for j in (1,2,3):
            np.testing.assert_array_equal(np.delete(z['initial_'+key][0],loc,axis=0),np.delete(z['initial_'+key][j],loc,axis=0))
        np.testing.assert_array_equal(z['initial_'+key][0],z['initial_'+key][3])
        np.testing.assert_array_equal(z['initial_'+key][1],z['initial_'+key][2])
    np.testing.assert_allclose(z['prev'][:,0],np.stack([pre['received'][-1]]*4),atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['prev'][:,1:],z['received'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['target'],z['received'],atol=2e-5,rtol=0)
    assert np.max(abs(z['target']-z['prev'][:,:-1]))<=.040002
    assert meta['names'][5]=='neck_pitch' and z['sub'].shape==(4,15,4)
    np.testing.assert_array_equal(z['sub'][:,4::5,0],z['q'][:,1:4,12])
    np.testing.assert_array_equal(z['sub'][:,4::5,1],z['v'][:,1:4,11])
    np.testing.assert_array_equal(np.delete(z['received'][0,0],5),np.delete(z['received'][1,0],5))
    np.testing.assert_array_equal(z['base_neck'][:,0],np.repeat(z['base_neck'][0,0],4))
    assert np.isfinite(z['sub']).all()
    tilt,speed,tests=checkmask(z)
    ok=np.logical_and.reduce(list(tests.values()))
    open_now=ready(z)
    steps=np.arange(start,551)
    checks.append(dict(tag=tag,world=w,first=first,fork=start,minimum_k=first-4+t,foot=['left','right'][h],
                       minimum=round(low,8),original=snap['original'],ready_at_fork=int(open_now[0,0]),
                       initial_target_gap=float(np.max(abs(z['received'][1,0]-z['received'][0,0])))))
    for j,arm in enumerate(meta['order']):
        info=meta['arms'][tag+'-'+arm]
        assert info['restore']['motion']==snap['motion'] and info['restore']['physical']==snap['proof']['physical']
        delay=cfg['wait']
        expected_gate=(np.arange(start,550)==first+1)&z['head'][j,:-1].astype(bool)&(z['offset'][j]<0)&(abs(z['base_neck'][j]-lo[5])<=2e-6)
        np.testing.assert_array_equal(expected_gate,z['eligible_neck'][j])
        active=expected_gate&arm.startswith('alternate')
        assert np.arange(start,550)[active].tolist()==info['applied']
        wanted=z['base_neck'][j].copy()
        assert cfg['neck_mode']=='measured_one_command'
        wanted[active]=z['q'][j,:-1,12][active]
        np.testing.assert_allclose(z['target'][j,:,5],wanted,atol=4e-7,rtol=0)
        np.testing.assert_allclose(z['received'][j,:,5],wanted,atol=1e-6,rtol=0)
        assert info['wait']==delay and np.all(z['delay'][j]==delay) and np.all(z['first_ready'][j]==first)
        fire=np.flatnonzero(open_now[j,:-1]&(steps[:-1]>=first+delay))
        entry=int(steps[fire[0]]) if len(fire) else None
        assert entry==info['entry'], (arm,entry,info)
        expected=np.maximum(-1,steps[:-1]-entry) if entry is not None else -np.ones(len(steps)-1)
        np.testing.assert_array_equal(z['offset'][j],expected)
        lost=np.flatnonzero(~ok[j,-150:])
        summary.append(dict(tag=tag,world=w,arm=arm,wait=delay,trigger=int(active[0]),first=first,entry=entry,elapsed=entry-first if entry else '',
            blocked=entry-first-delay if entry else '',head_blocked=int(z['head'][j,delay-1:entry-start].sum()) if entry else '',
            stable=int(ok[j,-150:].sum()),first_miss=int(lost[0])+401 if len(lost) else '',
            peak_rate=round(float(speed[j,-150:].max()),6),
            **{k:int((~v[j,-150:].astype(bool)).sum()) for k,v in tests.items()}))
        for i,k in enumerate(steps):
            trace.append(dict(tag=tag,arm=arm,k=k,wait=delay,ready=int(open_now[j,i]),active=int(entry is not None and k>=entry),
               speed=round(float(speed[j,i]),6),tilt=round(float(tilt[j,i]),6),left=int(z['feet'][j,i,0]),right=int(z['feet'][j,i,1]),
               head=int(z['head'][j,i]),left_bw=round(float(z['loads'][j,i,1]),7),right_bw=round(float(z['loads'][j,i,2]),7),
               gyro_age=int(z['ages'][j,i,0]),gravity_age=int(z['ages'][j,i,1]),good=int(ok[j,i])))
    for a,b in [(0,3),(1,2),(0,1),(3,2)]:
        row=dict(tag=tag,a=meta['order'][a],b=meta['order'][b])
        for key,diff,limit in [('target',z['received'],.00002),('rate',z['v'][...,3:6],.05),
                                ('feet',z['feet'],0),('head',z['head'][...,None],0)]:
            value=abs(diff[a].astype(float)-diff[b].astype(float))
            at=np.flatnonzero(value.max(-1)>limit)
            row[key]=int(steps[at[0]]) if len(at) else ''
            if key=='target':
                row['joint']=meta['names'][value[at[0]].argmax()] if len(at) else ''
                row['gap']=round(float(value[at[0]].max()),7) if len(at) else ''
        diffs.append(row)
emit('forks.csv',checks);emit('summary.csv',summary);emit('motion.csv',trace);emit('difference.csv',diffs)
assert len(summary)==16 and len(trace)==3200 and meta['elapsed_controls']==3184
print('Verified',len(checks),'matched snapshots,',len(summary),'holds,',len(trace),'measured states and',len(diffs),'paired comparisons')
