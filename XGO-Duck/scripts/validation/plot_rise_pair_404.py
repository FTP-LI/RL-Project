from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
p=Path(__file__).resolve().parents[2]/'records/reports/rise-pair-404'
def rows(f):
    with (p/f).open(encoding='utf8') as stream:return list(csv.DictReader(stream))
def main():
    apply_figure_style()
    a=rows('joints.csv');b=rows('body.csv')
    fig,axs=plt.subplots(2,2,figsize=(10.5,6.4),layout='constrained')
    for ax,(field,title) in zip(axs.flat,[('next_target','Left knee command (rad)'),('measured','Measured left knee (rad)'),('error','Previous command minus angle (rad)'),('tilt','Trunk tilt (deg)')]):
        for w,run,color,label in [('404','rise-route-replay','#107466','404 stable'),('404','rise-neck-first','#c94816','404 unstable'),('439','rise-neck-first','#455ab2','439 unstable')]:
            for n,role in enumerate(['selected-first','selected-repeat']):
                seq=[r for r in (b if field=='tilt' else a) if r['world']==w and r['role']==role and r['run']==run and r.get('joint','left_knee')=='left_knee' and 12<=int(r['dt'])<=(43 if field=='tilt' else 30)]
                ax.plot([int(r['dt']) for r in seq],[float(r[field]) for r in seq],c=color,label=label if not n else None,ls='--' if n else '-',lw=1.4)
        ax.axvline(19,ls=':',c='k')
        ax.set(title=title,xlabel='Steps since handoff')
    axs[0,0].legend(fontsize=8)
    fig.savefig(p/'comparison.png',dpi=145)
if __name__=='__main__':main()
