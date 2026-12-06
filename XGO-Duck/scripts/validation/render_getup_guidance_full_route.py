"""Show a missed and a reached case of the limiting command on a shared clock across repeats."""
import csv
import json
import os
import numpy as np
from roll_metrics import progress
from check_getup_35_transfer import ROOT,checked
from review_roll_landing_net_progress import read_window
from render_getup_recovery_stages import render_movie,plt
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-guidance-full-route'


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_guidance_full_route']
    src=checked(ROOT/node['collection'],node['collection_sha256']);folder=src.parent
    raw=json.loads(src.read_bytes());plan=json.loads((folder/'protocol.json').read_bytes())
    with (OUT/'command-losses.csv').open() as f:counts=list(csv.DictReader(f))
    with (OUT/'upstream-scenes.csv').open() as f:losses=list(csv.DictReader(f))
    worst=min(counts,key=lambda r:int(r['admitted']))
    group=worst['command'];sample=[r for r in losses if r['role']==worst['role'] and r['command']==group]
    # Choose a roll failure when one exists so the support-angle curve can explain the loss.
    bad=min(sample,key=lambda r:(r['first_failed_gate']!='insufficient-ground-supported-rotation',int(r['scene'])))
    w=int(bad['scene'])
    with np.load(checked(folder/'release-poses.npz',raw['release_sha256'])) as z:poses=z['poses']
    command=plan['seven_command']['groups'][group];roles=list(raw['branches'])
    both=set(command).intersection(*(set(raw['branches'][r]['command_entry_worlds']) for r in roles))
    ref=min(both,key=lambda i:(poses[i]!=poses[w],i))
    design=plan['composition'];start=design['roll_start_control'];end=min(raw['branches'][r]['controls'] for r in roles)
    roll_end=design['roll_to_base_stand_control'];release=design['release_control']
    controls=np.unique(np.r_[np.arange(101,600,10),np.arange(600,701,1),np.arange(705,1126,5),np.arange(1150,end+1,25),end])
    controls=controls[(controls<=end)&(controls>release)];poses_movie=[];labels=[];rows=[]
    series={};selected=[(role,world) for world in (w,ref) for role in roles]
    for role in roles:
        b=raw['branches'][role];s=dict(prefix=raw['prefix'],role=role,branch=b)
        tr=read_window(folder,s,[w,ref],release+1,end,('qpos','quaternion','ground_contact'))
        i=start-release-1;j=roll_end-release
        geometric,supported,_=progress({k:v[i:j] for k,v in tr.items() if k in ('quaternion','ground_contact')})
        for col,world in enumerate((w,ref)):
            q=tr['qpos'][:,col];t=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
            view=controls-release-1;series[role,world]=(q[view],t[view])
            for step,(geom,support) in enumerate(zip(np.degrees(geometric[:,col]),np.degrees(supported[:,col]))):
                rows.append(dict(role=role,world=world,roll_ms=20*step,geometric_deg=float(geom),ground_supported_deg=float(support)))
    save(OUT,'roll-comparison.csv',rows)
    for k in selected:
        q,t=series[k];poses_movie.append(q);labels.append(((controls-release)*20,t))
    render_movie(folder,OUT/'route-comparison.mp4',[w for r,w in selected],poses_movie,labels,[r for r,w in selected],range(len(controls)))
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,1,figsize=(7.3,5),sharex=True,layout='constrained')
    for ax,world in zip(axes,(w,ref)):
        for role in roles:
            v=[r for r in rows if r['role']==role and r['world']==world]
            ax.plot([r['roll_ms']*.001 for r in v],[r['ground_supported_deg'] for r in v],label=role)
        ax.set_title(f'{group}, scene {world}',loc='left');ax.set_ylabel('Supported turn (deg)')
        ax.axhline(330,ls=':',color='gray');ax.legend(frameon=False)
    axes[-1].set_xlabel('Time from roll request (s)');fig.savefig(OUT/'roll-comparison.png',dpi=150);plt.close(fig)
    (OUT/'video-selection.json').write_text(json.dumps(dict(command=group,limiting_role=worst['role'],miss=w,reference=ref,
        miss_stage=bad['first_failed_gate'],pose=[str(poses[i]) for i in (w,ref)],common_end_control=int(end)),indent=2))


if __name__=='__main__':main()
