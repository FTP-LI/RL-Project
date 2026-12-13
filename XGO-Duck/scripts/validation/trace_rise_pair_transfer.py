"""Measure response to standing handoff in the four archived full routes."""
import csv
import numpy as np
from analyze_walk_speed_tracking import read,ROOT,table,digest,ROLES
OUT=ROOT/'records/reports/rise-pair-transfer'
def main():
    with (OUT.parent/'route-prefix-audit/cases.csv').open() as f:
        known={(r['source'],r['role'],int(r['world'])):r for r in csv.DictReader(f)}
    traces=[];events=[];movie={}
    for tag,stage in [('accepted','online-standing-transfer'),('candidate','walk-stance-route')]:
        d=ROOT/'records/evaluations'/stage;meta=read(d/'collection.json')
        cfg=read(d/'protocol.json')
        names=cfg['walking']['joint_names']
        addr=np.array(meta['qpos_joint_addresses'])
        for role in ROLES:
            folder=d/role;info=meta['branches'][role]
            j=folder/'pivot-journal'
            assert digest(j/'live-standing-handoffs.json')==info['handoff_sha256']
            assert digest(j/'measured-targets.npz')==info['measured-targets.npz']
            entry={x['world']:x['control'] for x in read(j/'live-standing-handoffs.json')}
            with np.load(j/'measured-targets.npz') as z:
                planned=set(z['world'].tolist())
                commands={(int(w),int(k)):x for w,k,x in zip(z['world'],z['control'],z['target'])}
            parts=[]
            for ch in info['chunks']:
                if ch['last']<270 or ch['first']>500:continue
                path=folder/ch['file']
                assert digest(path)==ch['sha256']
                with np.load(path) as z:
                    parts.append({key:z[key] for key in ('qpos','qvel','angular_velocity','control','original_feet','head_contact')})
            t={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
            index={k:i for i,k in enumerate(t['control'])}
            assert set(entry)<=planned
            movie[tag+'_'+role]=t['qpos'][[index[k] for k in range(310,451)]][:,[404,439]]
            for w in sorted(planned|{404,439}):
                src=known[tag,role,w]
                pos=entry.get(w)
                base=dict(source=tag,role=role,world=w,rise=src['rise'],planned=int(w in planned),entry=pos if pos else '')
                seq=[]
                for k in range(pos-35,pos+101) if pos else range(310,451):
                    i=index[k];a=t['qpos'][i,w];rx,ry=a[4:6]
                    wx,wy,wz=t['angular_velocity'][i,w]
                    row=dict(**base,k=k,relative=k-pos if pos else '',left=int(t['original_feet'][i,w,0]),right=int(t['original_feet'][i,w,1]),
                        head=int(t['head_contact'][i,w]),height=a[2],tilt=np.degrees(np.arccos(np.clip(1-2*(rx**2+ry**2),-1,1))),
                        roll=wx,pitch=wy,yaw=wz,spin=np.linalg.norm([wx,wy,wz]))
                    for name in ('left_hip_yaw','left_hip_pitch','right_hip_pitch','left_knee','right_knee','neck_pitch','left_ankle','right_ankle'):
                        n=names.index(name)
                        angle=a[addr[n]]
                        prior=commands[w,k-1][n] if w in planned else None
                        row.update({name:angle,name+'_rate':t['qvel'][i,w,addr[n]-1],name+'_prior':prior if prior is not None else '',
                            name+'_lag':prior-angle if prior is not None else ''})
                    seq.append(row)
                traces.extend(seq)
                if not pos:
                    events.append(dict(**base));continue
                def at(fn):
                    return next((x['relative'] for x in seq if x['relative']>=0 and fn(x)),'')
                z=seq[35];assert z['k']==pos
                events.append(dict(**base,entry_tilt=z['tilt'],entry_pitch=z['pitch'],entry_yaw=z['yaw'],entry_speed=z['spin'],
                    left_hip=z['left_hip_pitch'],right_hip=z['right_hip_pitch'],left_knee=z['left_knee'],right_knee=z['right_knee'],
                    left_hip_lag=z['left_hip_pitch_lag'],right_hip_lag=z['right_hip_pitch_lag'],
                    left_off=at(lambda x:not x['left']),right_off=at(lambda x:not x['right']),yaw1=at(lambda x:abs(x['yaw'])>1),
                    tilt20=at(lambda x:x['tilt']>20),spin1=at(lambda x:x['spin']>1)))
    assert len(traces)>5000
    table(OUT/'events.csv',sorted(events,key=len,reverse=True));table(OUT/'signals.csv',traces)
    np.savez_compressed(OUT/'poses.npz',**movie)
    print(len(events),'cases',len(traces),'observations')
if __name__=='__main__':main()
