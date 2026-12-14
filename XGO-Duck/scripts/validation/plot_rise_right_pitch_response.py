"""Show the transfer time, speed trajectory and final hold without joining different branches."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-right-pitch-response'
def get(name):return list(csv.DictReader((out/name).open()))
rows=get('paired.csv')
fig,axs=plt.subplots(2,2,figsize=(11.7,7.1),sharex=True)
fig.subplots_adjust(left=.096,right=.95,top=.821,bottom=.127,hspace=.33,wspace=.23)
fig.suptitle('右髋俯仰目标减小0.02rad后的转速变化',fontsize=16,y=.982)
colors=['#17678f','#d0611f','#7c489c','#09806a']
for j,col in enumerate(colors):
    fig.text(.218+j*.16,.891,'━  第'+str(j+1)+'次恢复',color=col,fontsize=11)
for phase in [1,2]:
    group=[r for r in rows if int(r['phase'])==phase and r['arm']=='minus']
    for i in range(1,5):
        tests=[x for x in group if x['tag']==f'p{i}-s{phase}']
        if not tests:continue
        time=[int(x['ms']) for x in tests]
        yaw=[float(x['trial'])-(float(x['a'])+float(x['b']))*.5 for x in tests]
        speeds=[float(x['speed_delta']) for x in tests]
        for row,ys in enumerate((yaw,speeds)):
            ax=axs[row,phase-1]
            ax.plot(time,ys,color=colors[i-1],marker='o',lw=1.65,ms=4.5)
    for row in [0,1]:
        ax=axs[row,phase-1]
        ax.axhline(0,color='#333',lw=1,ls='--')
        ax.axvspan(56,64,color='#ddd7a1',alpha=.35,lw=0)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.22)
        ax.set_xticks([20,60,100,200])
        ax.set_ylabel(['绕竖直轴的速率差','躯干总转速差'][row]+'（rad/s）')
        if row==1:ax.set_xlabel('发出指令后的时间（ms）')
        if not row:ax.set_title(['先达到−0.6rad/s','再达到−1.6rad/s'][phase-1],fontsize=13,loc='left')
fig.text(.5,.015,'各点为试验值减两遍对照均值，零线下方表示减速。浅色竖条标出主要比较时刻。',ha='center',fontsize=10)
fig.savefig(out/'response.png',dpi=125)
