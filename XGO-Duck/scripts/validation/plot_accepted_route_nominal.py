from recount_accepted_route_nominal import OUT,rows
from plot_roll_neck_ablation import plt,apply_figure_style
import numpy as np
def main():
    apply_figure_style()
    data=rows('roll')
    fig,axs=plt.subplots(1,2,layout='constrained',figsize=(10,4.2))
    colors=['#31628b','#bf513c']
    labels=['Ready','Not ready']
    axes=['0.8 / first','0.8 / repeat','1.0 / first','1.0 / repeat']
    for i,(f,role) in enumerate([(f,r) for f in ('0.8','1.0') for r in ('selected-first','selected-repeat')]):
        for j,cat in enumerate(('1','0')):
            u=[x for x in data if x['friction']==f and x['role']==role and x['entry']=='1' and x['ready']==cat]
            if not u:continue
            counts=[int(x['off624_646']) for x in u]
            val=np.mean(counts)
            print(f,role,labels[j],len(u),sum(int(x['gap627']) for x in u),round(val,3))
            y=i+(j-.5)*.36
            axs[0].barh(y,val,.33,color=colors[j],label=labels[j] if i==0 else None)
            axs[0].text(val+.055,y,f'{val:.2f}',va='center',fontsize=9)
    axs[0].set_yticks(range(4),axes)
    axs[0].invert_yaxis();axs[0].margins(x=.2)
    axs[0].set(title='Steps 624–646',xlabel='Mean frames without ground contact')
    axs[0].legend(frameon=False,ncol=2,fontsize=8,loc='lower right',bbox_to_anchor=(1.,1.09))
    colors=['#31756d','#425eac','#9b5382','#c65325']
    ticks=rows('angles')
    for w,c in zip([85,140,450,649],colors):
        a=[x for x in ticks if x['friction']=='1.0' and x['role']=='selected-first' and int(x['world'])==w]
        xs=[int(x['k']) for x in a]
        ys=[float(x['angle'])-float(x['effective']) for x in a]
        axs[1].plot(xs,ys,label=str(w),c=c,lw=1.6)
    axs[1].axvspan(624,646,color='#8294a4',alpha=.12)
    axs[1].axvline(627,c='#666',ls=':',lw=1.)
    axs[1].set(title='Nominal friction / first run',xlabel='Control step',ylabel='Uncredited rotation (deg)',xlim=(600,657))
    axs[1].legend(frameon=False,ncol=4,fontsize=8,loc='lower right',bbox_to_anchor=(1.,1.09))
    fig.savefig(OUT/'landing.png',dpi=130)
if __name__=='__main__':main()
