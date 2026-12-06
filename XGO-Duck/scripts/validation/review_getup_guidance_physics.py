"""Score fixed scenes from physical traces and distinguish model differences from state differences."""
import json
import os
import numpy as np
import onnxruntime as ort
from check_getup_rebound import FIXED
from check_getup_35_transfer import ROOT,checked
from verify_getup_paired_route import stable_frames
from verify_getup_rebound import save
from render_getup_recovery_stages import render_movie,plt

KEY='getup_release_guidance_evaluation'
OUT=ROOT/'records/reports'/KEY.replace('_','-')


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][KEY]
    src=checked(ROOT/node['collection'],node['collection_sha256']);folder=src.parent;raw=json.loads(src.read_bytes())
    plan=json.loads((folder/'protocol.json').read_bytes());criteria=plan['environment']['criteria']
    scores=json.loads(checked(ROOT/node['result'],node['result_sha256']).read_bytes())['results']
    roles=('parent','repeat','control','candidate');names=plan['walking']['joint_names'];legs=np.array([s.startswith(('left','right')) for s in names])
    slots=dict(parent='getup-supine',repeat='getup-supine',control='guidance-control',candidate='guidance-candidate')
    options=ort.SessionOptions();options.intra_op_num_threads=1
    def actor(slot):
        info=plan['models'][slot]
        return ort.InferenceSession(str(checked(ROOT/info['model'],info['model_sha256'])),options,providers=['CPUExecutionProvider'])
    actors={r:actor(slots[r]) for r in ('parent','control','candidate')}
    def predict(r,x):
        s=actors[r];return np.stack([s.run(None,{s.get_inputs()[0].name:a[None]})[0][0] for a in x])
    rule=json.loads((ROOT/'records/reports/getup-pivot-stand-entry/decision.json').read_bytes())['setting']
    goal=np.asarray(rule['target_raw']);center=np.asarray(rule['velocity_center'])
    with np.load(checked(folder/'initial.npz',raw['initial_sha256'])) as z:req=z['requested_pose']
    with np.load(checked(folder/'release-poses.npz',raw['release_sha256'])) as z:act=z['poses']
    with np.load(checked(folder/'release-routing.npz',raw['release_routing_sha256'])) as z:route=z['latched_supine'].astype(bool)&~z['right'].astype(bool)
    prefix=stable_frames(folder/'shared',raw['prefix']['chunks'],plan,raw['qpos_joint_addresses'])
    pose_rows=[];fixed=[];fits=[];curves=[];visual={};states={};counter=[];same_fixed=[];early=[]
    for role in roles:
        branch=raw['branches'][role];sub=folder/role
        chunks=branch['chunks'];addresses=raw['qpos_joint_addresses']
        stable=np.concatenate([prefix,stable_frames(sub,chunks,plan,addresses)])
        dwell=round(criteria['hold_seconds']/criteria['step_dt']);release=round(criteria['freeze_seconds']/criteria['step_dt'])
        cum=np.vstack([np.zeros(len(req),int),np.cumsum(stable,axis=0)])
        windows=cum[dwell:]-cum[:-dwell]==dwell
        held=windows[release:].any(0)&windows[-1]&np.isin(act,list(plan['environment']['split']['groups']))
        stood=stable_frames(sub,chunks,plan,addresses,standing=True).all(0)
        qs=[];hs=[];fs=[]
        for ch in chunks:
            with np.load(checked(sub/ch['file'],ch['sha256'])) as z:
                qs.append(z['qpos'][:,FIXED]);hs.append(z['head_contact'][:,FIXED]);fs.append(z['original_feet'][:,FIXED].all(-1))
                rolled=z['roll_phase'][-1]==1
        entered=held&stood&rolled;states[role]=entered
        assert entered.sum()==scores[role]['accepted_roll_entry']
        for key,pose in [('actual',act),('requested',req)]:
            for label in plan['environment']['split']['groups']:
                mask=pose==label;d=scores[role]['getup'][key][label]
                assert (int(held[mask].sum()),int(mask.sum()))==(d['timely_holds'],d['episodes'])
                pose_rows.append(dict(role=role,basis=key,pose=label,held=d['timely_holds'],total=d['episodes']))
        q=np.concatenate(qs);head=np.concatenate(hs);feet=np.concatenate(fs)
        tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,:,4]**2+q[:,:,5]**2),-1,1)))
        with np.load(checked(sub/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
            obs=z['actor_input'];x=obs[3];sent=z['raw'][3];mode=z['mode'][3]
            if role=='parent':
                for w in (297,439):
                    early_x=obs[:14,w];baseline=predict('parent',early_x)
                    for group in ('control','candidate'):
                        transformed=predict(group,early_x)
                        for i,(before,after) in enumerate(zip(baseline,transformed)):
                            delta=after-before;peak=int(np.argmax(np.abs(delta)))
                            early.append(dict(scene=w,model=group,control=100+i,release_ms=20*i,
                                largest_joint=names[peak],largest_delta_rad=float(delta[peak]),
                                leg_change_rms_rad=np.mean(delta[legs]**2)**.5,leg_target_rms_rad=np.mean((after[legs]-goal[legs])**2)**.5))
        if role=='parent':
            for r,a in actors.items():
                y=predict(r,x[route]);pred=predict('parent',x[route])
                mask=(act[route]=='supine')&(np.linalg.norm(pred-goal,axis=1)>rule['threshold'])&(np.linalg.norm(x[route,20:34]-center,axis=1)>rule['velocity_threshold'])
                for index,w in enumerate(np.flatnonzero(route)):
                    if w in FIXED:same_fixed.append(dict(scene=w,model=r,eligible=int(mask[index]),leg_target_rms_rad=np.mean((y[index,legs]-goal[legs])**2)**.5))
                for label,idx in [('eligible',mask),('other_routed',~mask)]:
                    if idx.any():fits.append(dict(model=r,parent_observations=label,n=int(idx.sum()),
                        leg_target_rms_rad=np.mean((y[idx][:,legs]-goal[legs])**2)**.5))
        model='parent' if role=='repeat' else role
        np.testing.assert_allclose(predict(model,x[route]),sent[route],atol=3e-5,rtol=2e-5)
        for col,w in enumerate(FIXED):
            good=np.flatnonzero(windows[release:,w]);t=tilt[:,col]
            fixed.append(dict(role=role,scene=w,actual=act[w],routed=int(route[w]),first_hold_ms=int(good[0]*20) if len(good) else '',
                timely_and_final=int(held[w]),stood=int(stood[w]),rolled=int(rolled[w]),entered=int(entered[w]),
                min_tilt_deg=float(t[:450].min()),issued_leg_target_rms_rad=np.mean((sent[w,legs]-goal[legs])**2)**.5))
            if w in (297,439):
                visual[role,w]=(q[:,col],t)
                for i in range(450):
                    curves.append(dict(role=role,scene=w,release_ms=(i+1)*20,height_mm=q[i,col,2]*1000,tilt_deg=t[i],
                        head_contact=int(head[i,col]),both_feet=int(feet[i,col])))
    for r in roles[2:]:
        s=states[r];a,b=states['parent'],states['repeat']
        for label,mask in [('supine_policy',route),('all_other_policies',~route)]:
            counter.append(dict(role=r,group=label,total=int(mask.sum()),parent_first=int((mask&a).sum()),
                parent_repeat=int((mask&b).sum()),entered=int((mask&s).sum()),common_gained=' '.join(map(str,np.flatnonzero(mask&s&~a&~b))),
                common_lost=' '.join(map(str,np.flatnonzero(mask&~s&a&b)))))
    for filename,rows in [('fixed-eight',fixed),('postures',pose_rows),('same-input-step103',fits),('same-input-fixed',same_fixed),('early-command-difference',early),('physical-curves',curves),('route-attribution',counter)]:
        save(OUT,filename+'.csv',rows)
    selected=[('parent',297),('candidate',297),('parent',439),('candidate',439)]
    i=np.unique(np.r_[np.arange(0,120),np.arange(124,250,5),np.arange(259,450,10)])
    times=(i+1)*20
    render_movie(folder,OUT/'fixed-pair.mp4',[w for r,w in selected],[visual[k][0][i] for k in selected],
        [(times,visual[k][1][i]) for k in selected],[r for r,w in selected],range(len(i)))
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,1,layout='constrained',sharex=True,figsize=(7,5))
    for w,ax in zip((297,439),axes):
        for r in roles:ax.plot(np.arange(1,451)*.02,visual[r,w][1][:450],label=r,lw=1)
        ax.axhline(15,color='gray',ls=':');ax.set(title=f'Scene {w}',ylabel='Tilt (deg)');ax.legend(ncol=4,frameon=False)
    axes[-1].set_xlabel('Time after release (s)');fig.savefig(OUT/'fixed-pair.png',dpi=150);plt.close(fig)
    print(fits,flush=True)


if __name__=='__main__':main()
