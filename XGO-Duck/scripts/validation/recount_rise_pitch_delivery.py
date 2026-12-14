"""Reconstruct left hip pitch from archived path, memory and actual actuator targets."""
from pathlib import Path
import numpy as np
import csv,sys,hashlib,json,io
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-delivery'
prev=out.parent/'rise-after-transfer'
def table(f):return list(csv.DictReader(f.read_text(encoding='utf8').splitlines()))
def read(f):return json.loads(f.read_bytes())
def emit(name,items):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(items[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(items)
    f=out/name
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert f.read_text(encoding='utf8')==buf.getvalue(),name
traces=table(prev/'traces.csv')
with np.load(prev/'signals.npz') as z:signals=dict(z)
pars=read(base/'records/experiments/rise-knee-clock/parameters.json')
assert pars['walking']['joint_names'][2]=='left_hip_pitch'
lo,hi=np.array(pars['environment']['joint_limits'][2],np.float32)
home=np.float32(pars['policy_home']['stand-and-base'][2])
file=out/'inputs.npz'
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import verified,motor
    project=read(base/'project.json')
    buffers=[]
    for src in ('rise-support-delay','rise-knee-clock'):
        node=project['goal_execution'][src.replace('-','_')]
        path=verified(base/node['collection'],node['collection_sha256'])
        for role,b in read(path)['branches'].items():
            if role not in [t['role'] for t in traces if t['source']==src]:continue
            folder=path.parent/role
            sent,_=motor(folder,b)
            journal=folder/'pivot-journal'
            packets=read(verified(journal/'support.json',b['support.json']))['traces']
            events=read(verified(journal/'dwell-events.json',b['dwell-events.json']))
            selection=read(verified(journal/'measured-selection.json',b['measured-selection.json']))
            for rec in traces:
                if (src,role)!=(rec['source'],rec['role']):continue
                label=rec['world'];world=int(label);idx=int(rec['id'])
                sk,=[r for r in events[label] if r['skip']]
                info,=[r for r in selection if r['world']==world]
                with np.load(verified(journal/f'measured-path-{world}.npz',info['path_sha256'])) as z:
                    plan=z['planned_qpos'][:,9].astype(np.float32)
                hist={t['k']:t for t in packets[label]}
                mem=np.array([hist[k]['history'][2] for k in range(330,420)],np.float32)
                np.testing.assert_allclose(sent[230:320,world,2],[hist[k]['sent'][2] for k in range(330,420)],rtol=0,atol=2e-5)
                buffers.append(dict(index=idx,plan=plan,second=sk['control'],skip=sk['skip'],mem=mem,sent=sent[199:320,world,2]))
    buffers.sort(key=lambda d:d['index'])
    np.savez_compressed(file,**{k:np.stack([d[k] for d in buffers]) for k in buffers[0]})
with np.load(file) as z:inp=dict(z)
np.testing.assert_array_equal(inp['index'],np.arange(18))
rows=[];diagnosis=[]
for rec in traces:
    i=int(rec['id']);entry=int(rec['entry']);world=int(rec['world']);role=rec['role']
    source=out.parent/rec['source']
    with np.load(source/'excerpt.npz') as z:q=z['qpos'][z['roles'].tolist().index(role),:,z['worlds'].tolist().index(world)]
    loads={int(x['k']):x for x in table(source/'loads.csv') if x['role']==role and int(x['world'])==world}
    second=int(inp['second'][i]);skip=int(inp['skip'][i])
    advance=375-second-skip
    start=335-advance
    assert 300<=start<=second
    integral=np.float32(0)
    errors=[]
    for k in range(start,entry+25):
        clock=k+advance+skip*(k>=second)
        path=inp['plan'][i,min(clock-175,315)]
        pose=q[k-101];position=pose[9]
        # Before the force journal starts, audit the continuous-support reconstruction against every sent target.
        supported=k<330 or min(float(loads[k][s]) for s in ['left_bw','right_bw'])>=.01
        if supported and pose[2]>=.110 and 1-2*(pose[4]**2+pose[5]**2)>=np.cos(np.deg2rad(25)):
            integral=np.float32(np.clip(integral+np.float32(.1)*(path-position),-.12,.12))
        last,actual=inp['sent'][i,k-300:k-298]
        def deliver(v):return last+np.clip(np.clip(v,lo,hi)-last,-.04,.04)
        path_sent=deliver(path+integral)
        t=k-entry
        if t<0:
            errors.append(abs(path_sent-actual))
            continue
        request=home+inp['mem'][i,k-330]
        alpha=np.float32((t+1)/25)
        mixed=path_sent+alpha*(request-path_sent)
        pred=deliver(mixed)
        errors.append(abs(pred-actual))
        assert abs(actual-signals['target'][i,t,2])<1e-6 and position==signals['angle'][i,t,2]
        rows.append(dict(id=i,world=world,hold=rec['stable'],offset=t,k=k,previous=last,
            path=path,integral=integral,base=path_sent,request=request,blend=mixed,sent=actual,
            measured=position,next_measured=q[k-100,9],error=pred-actual,
            clipped=int(abs(mixed-last)>.040001),gap=actual-position,
            left=loads[k]['left_bw'],right=loads[k]['right_bw'],head=loads[k]['head_contact']))
    diagnosis.append(dict(id=i,world=world,k=entry,hold=rec['stable'],start=start,max_abs=float(max(errors)),checks=len(errors)))
print('worst reconstruction',max(x['max_abs'] for x in diagnosis))
assert max(x['max_abs'] for x in diagnosis)<2e-5,diagnosis
emit('hip.csv',rows);emit('audit.csv',diagnosis)
print('Verified',len(rows),'hip transfers across',sum(d['checks'] for d in diagnosis),'actual targets')
