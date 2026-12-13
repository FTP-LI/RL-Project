from pathlib import Path
from plot_roll_neck_ablation import apply_figure_style,plt
import csv
p=Path(__file__).resolve().parents[2]/"records/reports/rise-head-clearance"
a=list(csv.DictReader((p/'standing-left-yaw.csv').open()))
b=list(csv.DictReader((p/'standing-support-clock.csv').open()))
apply_figure_style()
f,axes=plt.subplots(2,2,figsize=(10,5.7),layout='constrained')
colors=['#2266a5','#078760','#c04320']
for ax,w,start in zip(axes[0],['439','672'],[344,345]):
    ax.axhline(0,color='#333333',lw=.8)
    ax.axvspan(338.9,start,color='#adb7c2',alpha=.23)
    for color,arm,label in zip(colors,['selected-first','selected-repeat','left-yaw'],['A','B','Yaw trial']):
        r=[x for x in a if x['arm']==arm and x['world']==w and 339<=int(x['k'])<=345]
        ax.plot([int(x['k']) for x in r],[float(x['gap_mm'])*1000 for x in r],'.-',label=label,c=color)
    ax.set(title='Left hip study   |   #'+w,ylabel='Head clearance (µm)',xlim=(338.9,345.1),xticks=range(339,346),ylim=(-65,57))
    ax.legend(loc='upper left',ncol=3,fontsize=8)
r=[x for x in b if x['arm']=='selected-first' and x['world']=='672' and 342<=int(x['k'])<=350]
for ax in axes[1]:
    ax.axvspan(342,345,color='#adb7c2',alpha=.23)
    ax.axvline(349,color='k',lw=.8,ls=':')
    ax.set(xlim=(342,350),xticks=range(342,351),xlabel='Control step',title='Load study   |   #672   |   A')
for color,key,label in zip(colors,('left_bw','right_bw','head_bw'),('Left foot','Right foot','Head')):
    axes[1,0].plot(range(342,351),[float(x[key]) for x in r],'o-',color=color,label=label,ms=3)
axes[1,0].set(ylabel='Normal force / weight',ylim=(-.02,.76))
axes[1,0].legend(loc='upper left',ncol=3,fontsize=8)
axes[1,1].plot(range(342,351),[float(x['tilt_deg']) for x in r],'o-',color='#2266a5',ms=4)
axes[1,1].axhline(19,color='#c04320',ls='--')
axes[1,1].set(ylabel='Measured tilt (°)')
f.savefig(p/'timing.png',dpi=155)
