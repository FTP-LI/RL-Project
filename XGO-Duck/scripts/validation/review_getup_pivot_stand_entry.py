"""Compare the measured handback with the same time in the other replay, including non-triggers."""
import json
import numpy as np
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save
from verify_getup_pivot_motion import longest
from render_getup_recovery_stages import render_movie,plt


def main():
    stage='getup_pivot_stand_entry'
    report=ROOT/'records/reports'/stage.replace('_','-')
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][stage]
    src=checked(ROOT/node['collection'],node['collection_sha256'])
    raw=json.loads(src.read_bytes());folder=src.parent
    entries=json.loads(checked(folder/'stand-entry.json',raw['stand_entry_sha256']).read_bytes())
    controls={r['scene']:r['control'] for r in entries}
    middle=json.loads(checked(folder/'middle-pivot/pivot-control.json',raw['middle_pivot_sha256']).read_bytes())
    plan=json.loads((folder/'protocol.json').read_bytes())
    pivot=plan['left_hip']['pivot']
    for r in middle['selection']:
        if r['eligible']:
            controls.setdefault(r['scene'],pivot['control']+r['duration_controls']+pivot['hold_controls'])
    if not controls:
        (report/'entry-review.json').write_text(json.dumps(dict(entries=entries,observed=0)))
        return
    scenes=sorted(controls)
    roles=['pivot-getup','release-command']
    rows=[];stats=[];data={}
    height_min=plan['environment']['criteria']['nominal_height_m']-plan['environment']['criteria']['height_tolerance_m']
    for role in roles:
        branch=raw['branches'][role];parts=[]
        for c in branch['chunks']:
            with np.load(checked(folder/role/c['file'],c['sha256'])) as z:
                parts.append({k:z[k][:,scenes] for k in ['qpos','original_feet','head_contact','angular_velocity']})
        tr={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
        with np.load(checked(folder/role/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
            target=z['actual_target'][:,scenes]
        for col,w in enumerate(scenes):
            q=tr['qpos'][:,col];angles=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
            head=tr['head_contact'][:,col];feet=tr['original_feet'][:,col].all(-1)
            k=controls[w];j=k-101
            data[role,w]=(q,angles,head,feet)
            for i in range(j-25,450):
                joints={}
                for name in ('left_knee','right_knee','neck_pitch','head_pitch'):
                    idx=plan['walking']['joint_names'].index(name)
                    joints[name+'_target_rad']=float(target[i,col,idx])
                    joints[name+'_angle_rad']=float(q[i,raw['qpos_joint_addresses'][idx]])
                rows.append(dict(role=role,scene=w,after_entry_ms=(i-j)*20,release_ms=(i+1)*20,
                    height_mm=float(q[i,2]*1000),tilt_deg=float(angles[i]),head_contact=int(head[i]),both_feet=int(feet[i]),**joints))
            win=slice(j,450)
            good=(~head & feet & (angles<=15) & (q[:,2]>=height_min))
            stats.append(dict(role=role,scene=w,entry_release_ms=(j+1)*20,entry_height_mm=q[j,2]*1000,
                entry_tilt_deg=angles[j],entry_head_contact=int(head[j]),entry_both_feet=int(feet[j]),
                peak_height_mm=q[win,2].max()*1000,longest_upright_supported_ms=20*longest(good[win]),
                longest_head_free_two_feet_ms=20*longest((~head&feet)[win]),height_at_9s_mm=q[449,2]*1000,tilt_at_9s_deg=angles[449]))
    save(report,'entry-curves.csv',rows);save(report,'entry-effects.csv',stats)
    (report/'entry-review.json').write_text(json.dumps(dict(entries=entries,observed=len(scenes)),indent=2))
    compare=[]
    for w in scenes:
        j=controls[w]-101
        a,angle_a,_,_=data[roles[0],w];b,angle_b,_,_=data[roles[1],w]
        distance=np.linalg.norm(a[:,:3]-b[:,:3],axis=-1)*1000
        # Compare rotations without depending on the sign of the stored quaternion.
        qa=a[:,3:7].astype(float);qb=b[:,3:7].astype(float)
        dot=np.sum(qa*qb,axis=1)/(np.linalg.norm(qa,axis=1)*np.linalg.norm(qb,axis=1))
        rotation=np.degrees(2*np.arccos(np.clip(abs(dot),0,1)))
        divergent=np.flatnonzero((distance[:j+1]>1)|(rotation[:j+1]>1))
        compare.append(dict(scene=w,handback_control=controls[w],position_difference_at_handback_mm=distance[j],
            orientation_difference_at_handback_deg=rotation[j],first_over_1mm_or_1deg_release_ms=int(20*(1+divergent[0])) if len(divergent) else '',
            max_position_delta_before_handback_mm=distance[:j+1].max(),max_orientation_delta_before_handback_deg=rotation[:j+1].max()))
    save(report,'pre-entry-pair.csv',compare)
    chosen=sorted(scenes,key=lambda w:(not any(r['scene']==w and r['accepted'] for r in entries),w))[:2]
    fig,axes=plt.subplots(len(chosen),2,squeeze=False,figsize=(8,2.8*len(chosen)),layout='constrained')
    poses=[];labels=[];video_scenes=[];video_roles=[]
    for row,w in enumerate(chosen):
        times=np.unique(np.r_[np.arange(-500,3020,20),np.arange(3100,5020,100)])
        for role in roles:
            q,angle,head,feet=data[role,w];j=controls[w]-101
            ix=np.clip(j+times//20,0,len(q)-1)
            poses.append(q[ix]);labels.append(((ix+1)*20,angle[ix]));video_roles.append(role);video_scenes.append(w)
            t=(np.arange(len(q))-j)*.02
            axes[row,0].plot(t,q[:,2]*1000,label=role);axes[row,1].plot(t,angle,label=role)
        for ax,y,threshold in zip(axes[row],('Height (mm)','Tilt (deg)'),(1000*height_min,15)):
            ax.set(title=f'Scene {w}',xlabel='Time from handback (s)',ylabel=y,xlim=(-.5,5))
            ax.axvline(0,color='gray',lw=1);ax.axhline(threshold,color='gray',ls=':',lw=1);ax.legend(frameon=False)
    fig.savefig(report/'entry.png',dpi=150);plt.close(fig)
    render_movie(folder,report/'entry.mp4',video_scenes,poses,labels,video_roles,range(len(times)))
    print('Reviewed',scenes,'video',chosen,flush=True)


if __name__=='__main__':main()
