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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-lag-pair'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
fig,axs=plt.subplots(3,1,figsize=(11,8.2),sharex=True)
fig.subplots_adjust(left=.11,right=.96,bottom=.12,top=.83,hspace=.54)
fig.patch.set_facecolor('#f9fbfd')
fig.text(.072,.94,'677号  |  第406、408步的左脚接触中断',fontsize=19,weight='bold',color='#16374c')
fig.text(.073,.89,'同一快照，两次运行。左脚接触取自评分标志，刷新后的载荷取自下一次控制决策。',fontsize=12)
rows=read('load_pairs.csv')
motion=read('motion.csv')
for a in axs:
    a.grid(axis='y',alpha=.23)
    for k in (406,408):a.axvspan(k-.19,k+.19,color='#ffe5cd')
    a.set_xticks(range(402,413))
    a.spines[['left','bottom']].set_color('#a1adbb')
for arm,tag,col in [('paired-a','候选甲','#097f82'),('paired-b','候选乙','#b7471d')]:
    logs=[r for r in rows if r['world']=='677' and r['role']==arm and int(r['k'])>=402]
    x=[int(r['k']) for r in logs]
    axs[0].plot(x,[int(r['score_left']) for r in logs],'-o',label=tag,color=col,lw=2)
    d=[r for r in motion if r['world']=='677' and r['role']==arm and 402<=int(r['k'])<=412]
    axs[2].plot(x,[float(r['speed']) for r in d],'-o',label=tag,color=col,lw=2)
axs[0].set_yticks([0,1],['失去接触','接触'])
axs[0].set_ylim(-.25,1.3)
axs[0].set_title('评分记录  /  左脚是否接触',loc='left')
for name,tag,col,marker in [('solved_left','最后一次求解','#b7471d','o'),('decision_left','下一次决策','#395fa5','s')]:
    axs[1].plot(x,[float(r[name]) for r in logs],'-'+marker,label=tag,color=col,lw=2)
axs[1].set_title('候选乙  /  左脚载荷',loc='left')
axs[1].set_ylabel('体重倍数')
axs[2].set_title('躯干转速',loc='left')
axs[2].set_ylabel('rad/s')
axs[2].axhline(1,ls='--',lw=1,color='#5f748a',label='上限')
axs[2].set_ylim(0,1.2)
for a in axs:a.legend(frameon=False,loc='lower right',bbox_to_anchor=(1,1),ncol=3)
axs[2].set_xlabel('控制步（每步20ms）')
fig.savefig(out/'contact.png',dpi=145)
