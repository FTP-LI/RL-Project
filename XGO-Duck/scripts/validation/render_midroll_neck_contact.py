"""Show the selected original and candidate on identical frames, then summarize all prior head cases."""
import csv
import numpy as np
from render_getup_recovery_stages import render_movie,plt
from review_roll_landing_net_progress import read_window
from test_roll_midpoint_neck_contact import KEY,ROLES,REPORT,route


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];src=route.ROOT/node['collection']
    raw=route.read(src,node['collection_sha256']);folder=src.parent
    with (route.ROOT/'records/reports/roll-entry-knee-pulse/same-scene-decomposition.csv').open() as f:
        cases=[r for r in csv.DictReader(f) if r['retained_surface']=='head' and int(r['critical_ms'])==620]
    cases.sort(key=lambda r:float(r['uncredited_at_critical_deg']))
    ids=[int(cases[-1]['world']),int(cases[0]['world'])]
    times=np.r_[np.arange(0,100),np.arange(100,251,3),np.arange(260,526,10)]
    poses={};series={}
    for role in (ROLES[0],ROLES[-1]):
        tr=read_window(folder,dict(prefix=raw['prefix'],role=role,branch=raw['branches'][role]),ids,600,1125,('qpos',))
        if role==ROLES[0]:entrance=tr['qpos'][0].copy()
        else:tr['qpos'][0]=entrance
        for i,w in enumerate(ids):
            q=tr['qpos'][times,i];poses[role,w]=q
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
            series[role,w]=((times+500)*20,tilt)
    keys=[(r,w) for w in ids for r in (ROLES[0],ROLES[-1])]
    render_movie(folder,REPORT/'contact-comparison.mp4',[w for _,w in keys],[poses[k] for k in keys],
                 [series[k] for k in keys],['control' if r==ROLES[0] else 'neck pulse' for r,w in keys],range(len(times)))
    with (REPORT/'contact-series.csv').open() as f:rows=list(csv.DictReader(f))
    from kernel import apply_figure_style
    apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(2,1,figsize=(7.4,4.8),sharex=True,layout='constrained')
    for role,label,style in zip(ROLES,['Control 1','Control 2','Neck pulse'],['-','--','-.']):
        sample=[r for r in rows if r['role']==role];t=sorted({int(r['time_ms']) for r in sample})
        angles=[];head=[]
        for ms in t:
            group=[r for r in sample if int(r['time_ms'])==ms]
            assert len(group)==22
            angles.append(np.median([float(r['neck_rad']) for r in group]))
            head.append(sum(int(r['head']) for r in group))
        axes[0].plot(t,angles,style,lw=1.4,label=label)
        axes[1].plot(t,head,style,lw=1.4)
    axes[0].set_ylabel('Median neck angle (rad)');axes[0].legend(ncol=3,frameon=False)
    axes[1].set_ylabel('Head contact (of 22)');axes[1].set_ylim(-.5,22.5)
    for ax in axes:ax.axvspan(540,640,color='0.88',zorder=-1)
    axes[1].set_xlabel('Time since roll request (ms)')
    fig.savefig(REPORT/'contact-response.png',dpi=175);plt.close(fig)

if __name__=='__main__':main()
