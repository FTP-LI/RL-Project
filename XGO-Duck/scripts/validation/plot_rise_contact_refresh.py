"""Show the actual geometry at the previous and refreshed states for each original run."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/rise-contact-refresh'
with (out/'focus.csv').open() as f:events=list(csv.DictReader(f))
blue,red,dark='#00698B','#B34721','#223549'
fig,ax=plt.subplots(2,3,figsize=(11.8,6.4),layout='constrained')
fig.suptitle('同一步号下，头部接触为何会改变',fontsize=16,color=dark,weight='bold')
for col,w in enumerate(['297','677','439']):
    a,b=ax[:,col]
    pair=[x for x in events if x['world']==w][:2]
    a.set_title(w+'号 · 第'+pair[0]['k']+'步',fontsize=14)
    for i,r in enumerate(pair):
        color=(blue,red)[i]
        y=[float(r[k]) for k in ('pre_um','at_um')]
        a.plot([0,1],y,label='原控制'+'甲乙'[i],lw=2,ls=['-','--'][i],marker=['o','s'][i],color=color,ms=7-i*2)
        a.annotate(f'{y[1]:+.2f}',xy=(1,y[1]),xytext=(6,4 if i==0 and w!='297' or i==1 and w=='297' else -13),textcoords='offset points',color=color,fontsize=10)
        vals=[float(r[k])*100 for k in ('prev_bw','decision_bw','next_bw')]
        b.bar(np.arange(3)+(-.18 if i==0 else .18),vals,.35,color=color)
    a.set(xticks=[0,1],xticklabels=['积分前','决策时'],xlim=(-.17,1.53))
    a.axhline(0,color=dark,lw=.9)
    a.set_ylim(*[(-7,5),(-36,40),(-3,41)][col])
    b.set(xticks=[0,1,2],xticklabels=['上次求解','决策读取','下次求解'],ylim=(0,19))
    if col==2:b.text(1,9,'两遍头部载荷均为0',color=dark,ha='center',fontsize=12)
    if col==0:
        a.set_ylabel('头部最低点距地面（μm）');b.set_ylabel('头部载荷（体重百分比）')
    if col==2:a.legend(loc='lower center',bbox_to_anchor=(.5,.088),ncol=2,frameon=False,fontsize=9)
    for z in (a,b):
        z.spines[['top','right']].set_visible(False);z.set_axisbelow(True);z.grid(axis='y',alpha=.2)
fig.savefig(out/'refresh.png',dpi=111)
