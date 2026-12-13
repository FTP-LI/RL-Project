"""Draw planned foot geometry, including the unchanged acceptance line."""
from plot_roll_neck_ablation import apply_figure_style,plt,ROOT
import csv
folder=ROOT/'records/reports/rise-tail-balance'
def main():
    with (folder/'tail.csv').open() as fp:
        rows=list(csv.DictReader(fp))
    apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,2,figsize=(9,5.1),layout='constrained',sharex=True,sharey=True)
    for i,w in enumerate(['316','595']):
        for j,role in enumerate(['selected-first','selected-repeat']):
            ax=axes[i,j]
            for group,color,style,label in [('original','#c54e23','-','Original A = B'),('reserve','#116a7f','--','Sole reserve')]:
                v=[r for r in rows if r['world']==w and r['role']==role and r['group']==group]
                ax.plot([int(r['control']) for r in v],[float(r['right_floor_mm']) for r in v],
                    color=color,ls=style,lw=1.9,label=label)
            ax.axhline(-.5,color='#352d46',ls=':',lw=1.5,label='Limit')
            ax.axhspan(-.58,-.5,color='#fff0ec',zorder=-1)
            ax.set(xlim=(375,491),ylim=(-.58,-.30),title=f'{w}  /  Entry {j+1}')
            if i:ax.set_xlabel('Planned step')
            if not j:ax.set_ylabel('Right sole (mm)')
            if (i,j)==(0,0):ax.legend(frameon=False,fontsize=8,ncol=3,loc='upper center')
            if (i,j)==(1,0):ax.text(385,-.36,'Original plan retained',color='#116a7f')
    fig.savefig(folder/'sole.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':main()
