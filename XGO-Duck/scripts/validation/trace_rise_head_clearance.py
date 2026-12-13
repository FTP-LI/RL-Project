"""Reconstruct mesh-plane clearance. Keep observations from different replays separate."""
from review_standing_transfer_repeatability import source,verified,window,motor,read,table,ROOT
import mujoco as mj
import numpy as np


OUT=ROOT/"records/reports/rise-head-clearance"

def main():
    cfg=read(ROOT/'configs/experiments/rise_head_clearance.json')
    m=mj.MjModel.from_binary_path(str(verified(ROOT/cfg['model'],cfg['model_sha256'])))
    data=mj.MjData(m)
    assert m.geom(0).type[0]==mj.mjtGeom.mjGEOM_PLANE and m.geom(0).pos[2]==0
    gid=m.geom("robot/head_collision").id
    mesh=m.mesh(m.geom(gid).dataid[0])
    start=mesh.vertadr[0]
    points=m.mesh_vert[start:start+mesh.vertnum[0]].astype(float)
    def gap(q):
        data.qpos[:]=q
        mj.mj_normalizeQuat(m,data.qpos)
        mj.mj_fwdPosition(m,data)
        return 1e3*(data.geom_xpos[gid,2]+np.min(points@data.geom_xmat[gid,6:]))
    snapshot=None
    for run in ('standing-left-yaw','standing-support-clock'):
        d,c,conf,proof=source(run)
        verified(d/'collection.json',cfg['sources'][run.replace('-','_')])
        if snapshot is None:snapshot=proof
        assert proof==snapshot
        rows=[]
        for role,b in c['branches'].items():
            assert c['early_restore'][role]==dict(physical=proof['proof'],planner=proof['memory'])
            folder=d/role
            t=window(folder,b,331,352)
            _,obs=motor(folder,b)
            logs=read(verified(folder/'pivot-journal/dwell-events.json',b['dwell-events.json']))
            with np.load(verified(folder/'endpoint-contact.npz',b['contact_sha256'])) as f:
                n=f['constraint_points'][331:353,:,1]
                np.testing.assert_array_equal(n>0,t['head_contact'])
            actual=run=='standing-support-clock'
            if actual:
                with np.load(verified(folder/'support-clock.npz',b['timing_sha256'])) as f:
                    loads=f['read'][1:23]
                    np.testing.assert_allclose(loads,f['after_loads'][:22],rtol=0,atol=2e-5)
                    np.testing.assert_allclose(loads,f['decision_loads'][1:23],rtol=0,atol=2e-5)
            for w in cfg['scenes']:
                log=logs[str(w)]
                entry=next(x['control'] for x in log if x['entry'])
                # The second dwell jump puts the path clock at 375. The threshold is 400.
                skip,=[x for x in log if x['skip']]
                first=int(skip['control'])+25
                assert conf['live_getup']['standing_start_deg']==19 and conf['upright_transfer']['consecutive']==1
                assert not any(x['control']<=352 and 'delivered' in x for x in log)
                for j,k in enumerate(range(331,353)):
                    x=obs[k-100,w]
                    tilt=np.degrees(np.arccos(np.clip(-x[5]/np.linalg.norm(x[3:6]),-1,1)))
                    value=gap(t['qpos'][j,w])
                    row=dict(world=w,arm=role,k=k,entry=entry,skip_step=skip['control'],earliest=first,points=int(n[j,w]),gap_mm=round(float(value),7),
                        tilt_deg=round(float(tilt),5),height_m=t['height'][j,w],gyro=np.linalg.norm(x[:3]))
                    if actual:
                        h,l,r=loads[j,w]
                        row.update(head_bw=h,left_bw=l,right_bw=r)
                    rows.append(row)
        table(OUT/(run+'.csv'),rows)
        print(run,len(rows),'sign mismatch',sum((r['points']>0)!=(r['gap_mm']<0) for r in rows))
        for r in rows:
            if r['k']==345: print(r['world'],r['arm'],r['entry'],r['gap_mm'],r['points'],r.get('head_bw',''))
if __name__=='__main__':main()
