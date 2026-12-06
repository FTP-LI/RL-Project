"""Frame-aligned replay of the two preselected cases from the shared roll entrance."""
import csv
import numpy as np
from render_getup_recovery_stages import render_movie,plt
from review_roll_landing_net_progress import read_window
from test_roll_entry_knee_pulse import KEY,ROLES,REPORT,route
from roll_metrics import progress


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY]
    src=route.ROOT/node['collection'];raw=route.read(src,node['collection_sha256'])
    folder=src.parent
    knee=raw["qpos_joint_addresses"][route.read(folder/"protocol.json")["walking"]["joint_names"].index("left_knee")]
    times=np.r_[np.arange(0,80),np.arange(80,250,3),np.arange(250,526,10)]
    series={};rows=[];entrance=None
    for role in ROLES:
        branch=dict(prefix=raw['prefix'],role=role,branch=raw['branches'][role])
        tr=read_window(folder,branch,[103,874],600,1125,('qpos','quaternion','ground_contact','roll_phase'))
        if entrance is None:entrance={k:v[0].copy() for k,v in tr.items()}
        else:
            for k in tr:tr[k][0]=entrance[k]
        _,turn,_=progress(tr)
        for i,w in enumerate((103,874)):
            q=tr['qpos'][:,i];tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
            series[role,w]=q[times],((times+500)*20,tilt[times])
            for k in range(451):
                rows.append(dict(role=role,world=w,ms=k*20,knee_angle_rad=float(q[k,knee]),roll_phase=int(tr['roll_phase'][k,i]),contact=int(tr['ground_contact'][k,i]),supported_deg=float(np.rad2deg(turn[k,i]))))
    with (REPORT/'paired-traces.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    keys=[(r,w) for w in (103,874) for r in (ROLES[0],ROLES[-1])]
    render_movie(folder,REPORT/'paired-roll.mp4',[w for r,w in keys],[series[k][0] for k in keys],
                 [series[k][1] for k in keys],['control' if r==ROLES[0] else 'knee pulse' for r,w in keys],range(len(times)))
    from kernel import apply_figure_style
    apply_figure_style(sizes=(10,8,7))
    fig,ax=plt.subplots(2,2,figsize=(8,5),layout='constrained',sharex='col',sharey='col')
    for i,w in enumerate((103,874)):
        for role,style in zip(ROLES,('-','--','-.')):
            points=[p for p in rows if p['role']==role and p['world']==w]
            for j,metric,horizon in [(0,'knee_angle_rad',400),(1,'supported_deg',9000)]:
                v=[p for p in points if p['ms']<=horizon and (j==0 or p['roll_phase']==1)]
                ax[i,j].plot([p['ms']/1000 for p in v],[p[metric] for p in v],style,label=role,lw=1.3)
        ax[i,0].set_ylabel(f'Scene {w}\nLeft knee (rad)');ax[i,1].set_ylabel('Supported turn (deg)')
        ax[i,1].axhline(330,ls=':',color='0.45');ax[i,0].axvspan(.02,.04,color='0.9',zorder=-2)
    for a in ax[1]:a.set_xlabel('Time since roll request (s)')
    ax[0,1].legend(frameon=False,fontsize=7,loc='lower right')
    fig.savefig(REPORT/'paired-roll.png',dpi=155);plt.close(fig)

if __name__=='__main__':
    main()
