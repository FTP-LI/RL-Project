"""Plot both diagnostic studies from their public tables."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
p=Path(__file__).resolve().parents[2]/'records/reports'
def rows(f):
    with f.open(encoding='utf8') as src:return list(csv.DictReader(src))
def main():
    apply_figure_style()
    d=p/'roll-support-signals'
    q=rows(d/'examples.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    for a,world,cols,threshold,title,unit in zip(ax,[893,1],[('inertial_hold','reference_hold'),('angle','effective')],[100,330],
                        ['#893   |   Hold after landing','#1   |   Rotation during roll'],['Consecutive samples','Angle (deg)']):
        sub=[x for x in q if int(x['world'])==world and int(x['k'])>=(660 if world==893 else 630)]
        for key,color,label in zip(cols,['#cc5427','#185b93'],(['Inertial only','Full checks'] if world==893 else ['Geometric','Effective'])):
            a.plot([int(x['k']) for x in sub],[float(x[key]) for x in sub],label=label,c=color)
        a.axhline(threshold,ls=':',c='k')
        a.axvline(762,ls='--',c='#6c7885')
        a.set(title=title,xlabel='Control step',ylabel=unit);a.legend(loc='upper left' if world==893 else 'lower right',fontsize=8)
    fig.savefig(d/'signals.png',dpi=145)
    d=p/'rise-tracking-pair'
    j=rows(d/'joints.csv');b=rows(d/'body.csv')
    fig,axs=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
    for ax,(key,field,title) in zip(axs.flat,[('neck_pitch','target','Previous neck target (rad)'),('left_knee','measured','Left knee angle (rad)'),('right_hip_roll','error','Right hip roll error (rad)'),('','tilt','Body tilt (deg)')]):
        for name,color in zip(['439','404','677','531'],['#b54111','#135699','#008066','#9062ac']):
            for i,arm in enumerate(['selected-first','selected-repeat']):
                sub=[v for v in (j if key else b) if v['world']==name and v['role']==arm and (not key or v['joint']==key) and 0<=int(v['dt'])<=(8 if key=='neck_pitch' else 38)]
                ax.plot([int(r['dt']) for r in sub],[float(r[field]) for r in sub],color=color,ls='--' if i else '-',lw=1.35,label='#'+name if not i else None)
        ax.set(title=title,xlabel='Steps since handoff')
        if field=='tilt':ax.axhline(20,ls=':',c='k')
    axs[0,0].legend(ncols=2,fontsize=8)
    fig.savefig(d/'tracking.png',dpi=145)
if __name__=='__main__':main()
