"""Check one observed handoff cue on separate complete route archives, without altering control."""
from review_standing_transfer_repeatability import verified,read,motor,table,ROOT,window
import numpy as np
import sys
OUT=ROOT/'records/reports/rise-trunk-axes'
def main(nominal):
    cfg=read(ROOT/'records/experiments/rise-trunk-axes/transfer.json')
    verified(ROOT/'configs/experiments/rise_trunk_axes.json',cfg['base'])
    g=read(ROOT/'project.json')['goal_execution']
    records=[]
    stages=[cfg['future'].replace('-','_')] if nominal else list(cfg['roots'])
    for stage in stages:
        node=g[stage]
        source=verified(ROOT/node['collection'],node['collection_sha256'] if nominal else cfg['roots'][stage])
        c=read(source)
        plan=read(verified(ROOT/node['protocol'],node['protocol_sha256']))
        assert plan['environment']['seed']==1257 and c['actual_slide_friction']==(1. if nominal else .8)
        assert c['actor_weights_unchanged'] and not c['learning_updates']
        with np.load(verified(source.parent/'release-poses.npz',c['release_sha256'])) as meta:poses=meta['poses']
        for role in ('selected-first','selected-repeat'):
            b=c['branches'][role];folder=source.parent/role
            log=read(verified(folder/'pivot-journal/dwell-events.json',b['dwell_events_sha256']))
            a=window(folder,b,101,600);sent,x=motor(folder,b)
            cr=plan['environment']['criteria']
            assert (cr['freeze_seconds'],cr['hold_seconds'],cr['deadline_seconds'],cr['step_dt'])==(2,3,8,.02)
            tilt=np.degrees(np.arccos((1-2*(a['qpos'][:,:,4:6].astype(float)**2).sum(2)).clip(-1,1)))
            omega=np.linalg.norm(a['angular_velocity'],axis=2)
            stable=((tilt<=cr['tilt_max_deg'])&(omega<=cr['angular_speed_max_rad_s'])&
                   (abs(a['height']-cr['nominal_height_m'])<=cr['height_tolerance_m'])&
                   a['original_feet'].all(-1)&a['active']&a['joint_envelope_ok'])
            counts=np.vstack([np.zeros(896,int),np.cumsum(stable[:450],axis=0)])
            timely=((counts[150:]-counts[:-150])==150).any(0)
            terminal=stable[300:450].all(0)
            roll=(a['mode'][-1]==1)&(a['roll_phase'][-1]==1)
            for num,ev in sorted(log.items(),key=lambda pair:int(pair[0])):
                w=int(num)
                found=[r['control'] for r in ev if r['entry']]
                if not found:continue
                entry,=found
                k=entry+cfg['step']
                sy=float(x[k-100,w,1])
                records.append(dict(run=stage.replace('_','-'),role=role,world=w,actual=poses[w],entry=entry,k=k,
                    sy=sy,wy=a['qvel'][k-101,w,4],flag=int(sy<cfg['threshold']),timely=int(timely[w]),
                    terminal=int(terminal[w]),roll=int(roll[w]),complete=int(timely[w] and terminal[w] and roll[w])))
            print(stage,role,len(records),flush=True)
    table(OUT/('nominal.csv' if nominal else 'transfer.csv'),records)
if __name__=='__main__':main('--nominal' in sys.argv)
