"""First eligibility and the preceding four input samples, not hindsight labels."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-readiness-signal'
data=list(csv.DictReader((out/'before.csv').open()))
fig,axes=plt.subplots(3,4,figsize=(11.6,6.7),sharex=True,sharey='row')
fig.subplots_adjust(top=.804,bottom=.147,left=.107,right=.98,wspace=.095,hspace=.19)
fig.suptitle('首次允许交接前，哪只脚承重更少？',fontsize=16,y=.993)
lines=[]
for col,w in enumerate([439,677,167,465]):
    axes[0,col].set_title(str(w)+'号')
    for role,color,label,ls in [('selected-first','#2E7195','原控制甲','-'),('selected-repeat','#BD6631','原控制乙','--'),('entry-wait','#038473','至少等待4拍','-')]:
        rr=[r for r in data if r['world']==str(w) and r['role']==role]
        k=np.array([int(r['k'])-int(r['eligible']) for r in rr])
        assert k.tolist()==[-4,-3,-2,-1,0]
        for row,key in enumerate(['observed_speed','observed_tilt','smaller']):
            vals=[float(r[key]) if row!=2 else min(float(r['left_bw']),float(r['right_bw'])) for r in rr]
            ax=axes[row,col]
            line,=ax.plot(k*20,vals,color=color,ls=ls,lw=1.8,label=label,marker='o',ms=3)
            if col==row==0:lines.append(line)
    for row,ax in enumerate(axes[:,col]):
        ax.grid(alpha=.15)
        ax.spines[['right','top']].set_visible(False)
        ax.set_xticks([-80,-60,-40,-20,0])
        if row==2:ax.axhline(.40,color='#943956',lw=1.2,ls=':')
    axes[-1,col].set_xlabel('相对时间（ms）')
for ax,txt in zip(axes[:,0],['角速度（rad/s）','观测倾角（°）','较小载荷／体重']):ax.set_ylabel(txt)
fig.legend(handles=lines,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
fig.text(.5,.017,'0ms为该遍首次允许交接的时刻。红色虚线表示待验证的0.40分界。三条线来自历史等待试验。',ha='center',fontsize=10)
fig.savefig(out/'before.png',dpi=112)
