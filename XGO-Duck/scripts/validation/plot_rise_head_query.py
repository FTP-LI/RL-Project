"""Show the geometry at solve start, force during the step, then the admission guard after integration."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-head-query'
def read(file):
    with (out/file).open(encoding='utf8') as f:return list(csv.DictReader(f))
data=read('geometry.csv')
colors=['#125a87','#bc4226']
fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
for j,(label,which,step,base) in enumerate([('297','legacy',36,347),('677','alternate',112,347)]):
    a,b,c=axes[:,j]
    for arm,color,off,mark in [('a',colors[0],-0.6,'o'),('b',colors[1],.6,'s')]:
        rows=[r for r in data if r['tag']==label and r['arm']==which+'-'+arm and step-16<=int(r['ms'])<=step+24]
        t=np.array([int(r['ms']) for r in rows]);head=np.array([float(r['historical_solve_bw'])*100 for r in rows])
        count=[int(r['points']) for r in rows];shift=[int(r['shifted']) for r in rows]
        a.plot(t,count,marker=mark,lw=2,c=color,label='原位'+('甲' if arm=='a' else '乙'),ms=6,mfc=color if arm=='a' else 'none')
        b.plot(t,shift,marker=mark,lw=2,c=color,label='平移'+('甲' if arm=='a' else '乙'),ms=6,mfc=color if arm=='a' else 'none')
        c.bar(t+off,head,width=1.2,color=color,label='历史甲' if arm=='a' else '历史乙')
    for ax in (a,b,c):
        ax.set_xticks(t);ax.set_axisbelow(True);ax.grid(axis='y',color='#e1e8ee')
        ax.axvspan(step-1.5,step+1.5,color='#f1d698',alpha=.42,zorder=0)
        ax.legend(ncol=2,loc='upper left',fontsize=10,frameon=False)
    for ax in (a,b):ax.set_ylim(-.2,2.85);ax.set_yticks([0,1,2]);ax.set_ylabel('接触点数')
    c.set_ylim(0,max(20,head.max()*1.5));c.set_ylabel('头部载荷（体重百分比）')
    a.set_title(label+'号 · 最少等待'+('1' if j==0 else '3')+'拍',weight='bold',loc='left')
    c.set_xlabel('从第%d步开始的时间（ms）'%base)
fig.suptitle('头部接触与受力  ·  横坐标为每次4ms求解的起点，柱高为该段历史载荷',fontsize=15)
fig.savefig(out/'contacts.png',dpi=135,facecolor='white',bbox_inches='tight');plt.close(fig)

rows=read('profiles.csv')
fig,axes=plt.subplots(3,2,figsize=(12,7.6),layout='constrained')
for i,tag in enumerate(['297','677','439']):
    for j,key in enumerate(['right_ankle','right']):
        ax=axes[i,j]
        for k,arm in enumerate(['legacy-a','legacy-b','alternate-a','alternate-b']):
            block=[r for r in rows if r['tag']==tag and r['arm']==arm and -4<=int(r['age'])<=12]
            ax.plot([int(r['age']) for r in block],[float(r[key])*(100 if j else 1) for r in block],
                color=colors[k//2],ls='--' if k%2 else '-',marker=['o','x','s','+'][k],mfc='none',
                lw=1.5,ms=5,label=['1拍甲','1拍乙','3拍甲','3拍乙'][k])
        ax.axvline(0,color='#3b535c',ls=':',lw=1)
        ax.grid(axis='y',color='#e1e8ee')
        ax.set_xticks(range(-4,13,2))
        ax.set_ylabel(tag+'号')
        if not j:ax.set_yticks([-1,0,1],['负向限幅','未达上限','正向限幅']);ax.set_ylim(-1.3,1.3)
        if i==0:ax.set_title(['右踝每拍目标的变化','右脚载荷（体重百分比）'][j])
        if i==2:ax.set_xlabel('距实际站立接手的拍数')
axes[0,0].legend(fontsize=9,loc='upper center',ncol=4,frameon=False)
fig.suptitle('按实际交接对齐  ·  每拍20ms，限幅为每拍0.04rad',fontsize=15)
fig.savefig(out/'alignment.png',dpi=135,facecolor='white',bbox_inches='tight')
