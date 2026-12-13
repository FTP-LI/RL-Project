"""Summarize independent physical replays. Keep original outcomes separate from new contacts."""
from analyze_walk_speed_tracking import ROOT,read,digest,dump,table,ROLES
import numpy as np,csv
STAGE='roll-contact-margin'
OUT=ROOT/'records/reports'/STAGE
RAW=ROOT/'records/evaluations'/STAGE
def rows(p):return list(csv.DictReader(p.open()))
def main():
    cfg=read(ROOT/'configs/experiments/roll_contact_margin.json')
    plan=read(ROOT/'configs/experiments/walk_stance_route.json')
    orig=OUT.parent/'roll-forward-shortfall'
    joints=plan['walking']['joint_names']
    refs=rows(orig/'worlds.csv')
    points=[];motors=[];matches=[];load=[];summary=[];sources={}
    for role in ROLES:
        src=RAW/'original-b'/role/'entry'
        v=read(src/'response.json')
        assert digest(src/'support.npz')==v['sha256']
        assert read(src/'start.json')['source']==cfg['snapshots'][cfg['source']+'/'+role]
        sources[role]=v
        t=dict(np.load(src/'support.npz'))
        np.testing.assert_array_equal(t['k'],np.arange(617,628))
        assert t['servo'].shape==(55,896,14,14)
        ids=np.flatnonzero(t['entered'])
        before={int(a['world']):int(a['air625']) for a in refs if a['role']==role}
        assert set(ids)==set(before)
        off=~t['ground'][8]
        for w in ids:
            matches.append(dict(role=role,world=w,old_off=before[w],new_off=int(off[w]),had_head624=int(t['head'][7,w]),was_head625=int(t['head'][8,w]),
                load480=t['load'][159,w,1],load500=t['load'][179,w,1],
                loaded_ms=int((t['load'][160:180,w,1]>.01).sum()),mean_bw=t['load'][160:180,w,1].mean()))
        for k in t['k']:
            j=k-617
            part=t['servo'][j*5:j*5+5,ids]
            for m,joint in enumerate(joints):
                a=part[:,:,m].reshape(-1,14)
                def delta(col,n):return int((np.abs(a[:,col]-a[:,n])>1e-6).sum())
                motors.append(dict(role=role,k=k,joint=joint,n=len(a),voltage_sat=int(np.isclose(abs(a[:,5]),a[:,7],atol=1e-5).sum()),
                    smooth_minus=delta(8,4),voltage_minus=delta(9,5),torque_minus=delta(10,6),
                    smooth_plus=delta(11,4),voltage_plus=delta(12,5),torque_plus=delta(13,6),
                    change_minus=np.median(a[:,10]-a[:,6]),change_plus=np.median(a[:,13]-a[:,6])))
            for flag in (0,1):
                mask=t['entered']&(off==flag)
                pulse=t['load'][j*20:j*20+20,:,1][:,mask]
                summary.append(dict(role=role,k=k,off625=flag,count=mask.sum(),head=t['head'][j,mask].sum(),
                    mean_bw=np.median(pulse.mean(0)),median_ms=np.median((pulse>.01).sum(0)),
                    pitch_rate=np.median(t['gyro'][j,mask,1]),neck_speed=np.median(t['qvel'][j,mask,11])))
            for w in [82,94,461,725,768]:
                mask=slice(j*20,j*20+20)
                motors_at=t['servo'][j*5:j*5+5,w,5]
                points.append(dict(role=role,world=w,k=k,old_off=before[w],new_off=int(off[w]),head=int(t['head'][j,w]),
                    mean_bw=t['load'][mask,w,1].mean(),peak_bw=t['load'][mask,w,1].max(),neck=t['qpos'][j,w,12],neck_speed=t['qvel'][j,w,11],
                    target=motors_at[0,0],torque=motors_at[0,6],plus=motors_at[0,13],minus=motors_at[0,10]))
        for i,ms in enumerate(t['ms']):
            for flag in (0,1):
                mask=t['entered']&(off==flag)
                v=t['load'][i,mask,1]
                load.append(dict(role=role,ms=ms,off625=flag,count=mask.sum(),loaded=(v>.01).sum(),head_bw=np.median(v),all_bw=np.median(t['load'][i,mask,0])))
        print(role,len(ids),'off',off[ids].sum(),'prior',sum(before.values()),'both',sum(off[w]&before[w] for w in ids))
    for name,a in [('cases',points),('actuators',motors),('matches',matches),('load',load),('groups',summary)]:table(OUT/(name+'.csv'),a)
    dump(OUT/'sources.json',sources)
if __name__=='__main__':main()
