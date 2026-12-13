"""Plot selected paired route samples, with an event at the first absent right contact."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
BASE=Path(__file__).resolve().parents[2]/'records/reports/rise-pair-transfer'
def main():
    apply_figure_style(sizes=(11,10,9))
    with (BASE/'signals.csv').open() as fh:raw=list(csv.DictReader(fh))
    fig,ax=plt.subplots(3,3,figsize=(12,8.4),layout='constrained')
    for i,w in enumerate(['404','439','672']):
        for j,(field,title) in enumerate([('left_hip_yaw','Left hip yaw (rad)'),('yaw','Trunk yaw rate (rad/s)'),('tilt','Tilt (deg)')]):
            a=ax[i,j]
            for tag,role,label,color,ls in [('accepted','selected-first','Accepted A','#234766','-'),('accepted','selected-repeat','Accepted B','#00775c','--'),('candidate','selected-first','Candidate A','#ad4219','-'),('candidate','selected-repeat','Candidate B','#8f478b','-.')]:
                seq=[r for r in raw if r['relative'] and -5<=int(r['relative'])<=70 and r['source']==tag and r['role']==role and r['world']==w]
                if not seq:continue
                a.plot([int(r['relative']) for r in seq],[float(r[field]) for r in seq],label=label,c=color,ls=ls,lw=1.55)
                first=next((r for r in seq if r['right']=='0' and int(r['relative'])>=0),None)
                if first:a.scatter([int(first['relative'])],[float(first[field])],s=34,marker='o',color=color,edgecolors='white',lw=.6,zorder=6)
            a.axvline(0,lw=.8,c='#7c8285',ls=':')
            a.axhline((.14,-1,20)[j],lw=.8,c='#7c8285',ls=':')
            if j==0:a.set_ylabel('Case '+w)
            if i==0:a.set_title(title)
            if i==2:a.set_xlabel('Steps since handoff (20 ms)')
    fig.legend(*ax[1,0].get_legend_handles_labels(),loc='outside upper center',ncols=4)
    fig.savefig(BASE/'handoff.png',dpi=132)
    plt.close(fig)
if __name__=='__main__':main()
