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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-floor'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
arms=['selected-first','selected-repeat','support-a','support-b','floor-a','floor-b']
names=['原控制甲','原控制乙','支撑甲','支撑乙','倾角甲','倾角乙']
colors=['#66737e','#66737e','#c58620','#c58620','#08756d','#08756d']
samples={(r['role'],int(r['world'])):r for r in read('decisions.csv')}
results={(r['role'],int(r['world'])):r for r in read('focus.csv')}
fig,axs=plt.subplots(2,3,figsize=(13.8,8.8))
fig.subplots_adjust(left=.092,right=.96,bottom=.105,top=.825,hspace=.42,wspace=.39)
fig.text(.055,.94,'站立交接  |  等待时间和连续持稳',fontsize=20,weight='bold',color='#213e54')
fig.text(.055,.89,'横线从首次允许交接延伸到实际接手。圆点表示接手，右侧列出第401至550步的合格拍数。',fontsize=12)
for ax,w in zip(axs.flat,[346,297,439,677,223,352]):
    ax.set_title(str(w)+'号'+('（额外观察）' if w in [346,352] else '（正式名单）'),loc='left',fontsize=13)
    series=[samples.get((a,w)) for a in arms]
    lo=min(int(r['first']) for r in series if r)-1
    hi=max(int(r['entry'] or 430) for r in series if r)+1
    ax.set_xlim(lo,hi)
    ax.set_ylim(-.55,5.6)
    ax.set_yticks(range(6),names[::-1])
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True,nbins=5))
    ax.grid(axis='x',alpha=.23)
    ax.set_axisbelow(True)
    for i,r in enumerate(series):
        y=5-i
        if r and r['entry']:
            x1=int(r['first']);x2=int(r['entry'])
            ax.plot([x1,x2],[y,y],color=colors[i],lw=3)
            ax.scatter(x1,y,s=52,facecolor='white',edgecolor=colors[i],linewidth=1.8,zorder=3)
            ax.scatter(x2,y,s=28,color=colors[i],zorder=4)
        n=int(results[arms[i],w]['stable_controls'])
        ax.text(1.025,y,str(n),ha='left',va='center',color='#08756d' if n==150 else '#a14420',weight='bold',transform=ax.get_yaxis_transform())
    ax.axhline(1.5,color='#e0e6ee')
    ax.axhline(3.5,color='#e0e6ee')
fig.text(.5,.03,'控制步（每步20ms）',ha='center')
fig.savefig(out/'timing.png',dpi=130)
