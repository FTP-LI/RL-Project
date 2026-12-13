from plot_roll_neck_ablation import apply_figure_style,plt
from recount_rise_trunk_axes import OUT,read,json
import numpy as np
def main():
    apply_figure_style()
    x=read(OUT/'axes.csv')
    p=json.loads((OUT/'separation.json').read_bytes())
    fig,axes=plt.subplots(2,2,figsize=(10.3,6.0),layout='constrained')
    for j,col in enumerate(['404','combined']):
        for i,prefix in enumerate('ws'):
            ax=axes[i,j]
            for axis,c,label in zip('xyz',['#008178','#d34a29','#4a61b6'],['Roll','Pitch','Yaw']):
                series=p[col][prefix+axis]['gaps']
                a=np.arange(-10,19)
                ax.plot(a,[series[str(n)] for n in a],lw=1.65,c=c,label=label)
            ax.axvline(0,color='#687388',lw=1,ls=':')
            ax.axhspan(-.05,.05,alpha=.12,color='#78919e')
            ax.axhline(0,c='#869194',lw=.65)
            ax.set(xlim=(-10,18),ylim=(-.24,.24),xticks=[-10,-5,0,4,8,12,18])
            if j==0:ax.set_ylabel(('Physical' if not i else 'Policy input')+' gap (rad/s)')
            if i==0:ax.set_title(['Case 404  /  first four runs','All three cases  /  six runs each'][j])
            else:ax.set_xlabel('Steps since handoff (20 ms each)')
    axes[1,1].annotate('Step 8',xy=(8,.108),xytext=(2,.17),arrowprops=dict(arrowstyle='->',color='#444'),fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
    fig.savefig(OUT/'rates.png',dpi=133)
if __name__=='__main__':main()
