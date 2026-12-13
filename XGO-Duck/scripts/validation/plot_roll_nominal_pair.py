"""Show observed contact types and cumulative uncredited angular travel."""
from plot_roll_neck_ablation import apply_figure_style,plt,ROOT
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import csv
folder=ROOT/'records/reports/roll-nominal-pair'
def main():
    with (folder/'contacts.csv').open() as f:
        rows=list(csv.DictReader(f))
    apply_figure_style(sizes=(11,10,9))
    colors=['#d95f34','#086670','#8799bf','#c5cdd4']
    labels=['No contact','Head','Foot','Other']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.2),layout='constrained',gridspec_kw={'width_ratios':[2.8,1]})
    grid=[]
    ticks=[]
    loss=[]
    for w in ['85','140','450','649']:
        for role in ['selected-first','selected-repeat']:
            v=[r for r in rows if r['world']==w and r['role']==role]
            ticks.append(w+('  A' if role=='selected-first' else '  B'))
            grid.append([0 if r['ground']=='0' else 1 if r['head']=='1' else 2 if r['left']=='1' or r['right']=='1' else 3
                         for r in v if 621<=int(r['k'])<=646])
            loss.append([sum(float(r['missed_deg']) for r in v if lo<=int(r['k'])<=hi)
                         for lo,hi in [(623,631),(600,622),(632,700)]])
    ax.imshow(grid,cmap=ListedColormap(colors),vmin=0,vmax=3,interpolation='nearest',aspect='auto',extent=(620.5,646.5,7.5,-.5))
    for j in range(0,8,2):
        x=next(i for i,(a,b) in enumerate(zip(grid[j],grid[j+1])) if a!=b and 0 in (a,b))
        ax.add_patch(plt.Rectangle((620.5+x,j-.5),1,2,fill=False,color='black',linewidth=1.8))
    ax.set(yticks=range(8),yticklabels=ticks,xticks=range(621,647,2),xlabel='Control step',title='Contact at each recorded step')
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],loc='upper center',bbox_to_anchor=(.5,-.19),ncol=4,frameon=False,fontsize=9)
    v=np.array(loss)
    bx.barh(range(8),v[:,0],color='#086670')
    bx.barh(range(8),v[:,1:].sum(axis=1),left=v[:,0],color='#c5cdd4')
    bx.set(yticks=[],ylim=(7.5,-.5),title='Uncredited angle',xlabel='Degrees to peak')
    bx.legend(handles=[Patch(color='#086670',label='623–631'),Patch(color='#c5cdd4',label='Other steps')],loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2,frameon=False,fontsize=8)
    for a in [ax,bx]:
        for y in [1.5,3.5,5.5]:a.axhline(y,color='white',lw=2)
    fig.savefig(folder/'contacts.png',dpi=135)
    plt.close(fig)
if __name__=='__main__':main()
