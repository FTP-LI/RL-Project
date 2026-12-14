"""Compare only archived interventions with verified shared recoveries. Display the full recovery count separately."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-gate-coverage'
rows=list(csv.DictReader((out/'timing.csv').open()))
fig,axes=plt.subplots(2,1,figsize=(10.2,6.2),sharex=True,sharey=True)
fig.subplots_adjust(top=.805,bottom=.15,left=.092,right=.96,hspace=.15)
fig.suptitle('站立评分开始前后，哪些方案让转速及时回落？',fontsize=16,y=.995)
lines=[]
for row,w in enumerate([439,677]):
    ax=axes[row]
    for tag,color,title in [('rise-entry-tilt','#A53860','倾角条件交接'),('rise-entry-wait','#D67A1B','交接至少等4拍'),('rise-early-integral','#006F83','早期腿部补偿减半')]:
        data=[v for v in rows if int(v['world'])==w and v['source']==tag]
        x=np.array([int(r['k']) for r in data])
        y=np.array([float(r['speed']) for r in data])
        line,=ax.plot(x,y,c=color,lw=1.8,label=title)
        if row==0:lines.append(line)
        ax.scatter(x[x==401],y[x==401],s=30,c=color,zorder=6)
    ax.axhline(1,c='#42424b',ls='--',lw=.9);ax.axvspan(401,425,color='#D6EEE7',alpha=.65)
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.1)
    ax.set_xlim(360,425);ax.set_ylim(0,1.08*max(float(r["speed"]) for r in rows));ax.set_xticks([360,365,370,375,380,385,390,395,401,405,410,415,420,425])
    ax.set_ylabel('总角速度（rad/s）')
    ax.text(.91,.82,str(w)+'号',transform=ax.transAxes,fontsize=12)
axes[-1].set_xlabel('控制步号')
fig.legend(handles=lines,loc='upper center',bbox_to_anchor=(.5,.936),ncol=3,frameon=False)
fig.text(.5,.014,'绿色从第401步开始，虚线为1rad/s。每条线来自独立试验，只用于比较时间，不跨批次合计恢复数。',ha='center',fontsize=10)
fig.savefig(out/'transfer.png',dpi=114)
