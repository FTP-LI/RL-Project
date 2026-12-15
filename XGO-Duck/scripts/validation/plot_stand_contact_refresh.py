"""Plot archived observations. No physics or device I/O."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/stand-contact-refresh'
with np.load(out/'feet.npz') as z:
    i=z['roles'].tolist().index('floor-b')
    a=z['cached'][i,18:28,677]
    b=z['fresh'][i,18:28,677]
    c=z['points'][i,18:28,677]
fig,ax=plt.subplots(figsize=(9.8,3.5))
for j,mask in enumerate([a[:,0],b[:,0],a[:,1],b[:,1]]):
    for t,on in enumerate(mask):
        ax.barh(j,.90,left=t+419-.45,height=.80,color='#21786f' if on else '#b84c36')
        label=(str(c[t,j//2])+'点') if j%2 else ('接触' if on else '离地')
        ax.text(419+t,j,label,ha='center',va='center',fontsize=10,color='white')
ax.set(ylim=(3.6,-.6),xlim=(418.45,428.55),yticks=range(4),yticklabels=['左脚评分','左脚刷新','右脚评分','右脚刷新'],
       xticks=range(419,429),xlabel='控制步号（每步20ms）')
ax.tick_params(length=0)
ax.set_title('677号倾角乙的脚部接触与约束点数',pad=15,fontweight='bold',fontsize=15)
fig.tight_layout()
fig.savefig(out/'refresh.png',dpi=120)
