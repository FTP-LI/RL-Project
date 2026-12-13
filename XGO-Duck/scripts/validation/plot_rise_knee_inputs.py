from recount_rise_knee_inputs import OUT,rows
from plot_roll_neck_ablation import plt,apply_figure_style
def main():
    apply_figure_style()
    data=rows(OUT/'factors.csv')
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharey=True)
    for ax,w in zip(axs,['404','439']):
        u=[v for v in data if v['world']==w and v['role']=='knee-reversal' and int(v['end'])==int(v['start'])+1]
        for i,(k,label,c) in enumerate([('omega','Trunk rate','#245da1'),('gravity','Gravity','#b77b12'),('position','Joint angles','#428167'),('velocity','Joint rates','#7b818e'),('memory','Action history','#a53753')]):
            ax.bar([j+(i-2)*.16 for j in range(5)],[float(r[k]) for r in u],.15,color=c,label=label)
        ax.axhline(0,color='#384455',lw=.75)
        ax.set_xticks(range(5),[v['start']+'–'+v['end'] for v in u])
        ax.set(title='Case '+w+'   /   knee reversal',xlabel='Steps since handoff')
        ax.grid(axis='y',alpha=.22)
    axs[0].set_ylabel('Contribution to policy target change (rad)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',ncol=5,fontsize=9,frameon=False)
    fig.savefig(OUT/'contributions.png',dpi=135)
if __name__=='__main__':main()
