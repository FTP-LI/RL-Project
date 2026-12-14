"""Compare right-foot loads under identical recorded inputs."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/roll-sole-motion'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))

rows=read('example.csv')
fig,axes=plt.subplots(2,2,figsize=(11.5,6.25),gridspec_kw={'width_ratios':[1.15,1]})
for i,w in enumerate([893,17]):
    a,b=axes[i]
    def series(method):
        sub=[r for r in rows if r['method']==method and int(r['world'])==w]
        return lambda key:np.array([float(r[key]) for r in sub])
    values=series('motion');k=values('k')
    a.plot(k,abs(values('signed_mm')),color='#2866a3',marker='.',lw=2,label='高度差绝对值')
    a.plot(k,values('delta_mm'),color='#b04b2d',marker='.',lw=2,label='相邻两拍变化量')
    a.axhline(1,ls=':',color='#333')
    a.set(xlim=(664,678),ylim=(0,1.1 if i==0 else 3.5),ylabel=f'{w}号（mm）')
    a.axvline(671 if i==0 else 667,color='#777',ls='--',lw=1)
    begin,end=(756,771) if i==0 else (760,766)
    for tag,label,color in [('original','原始接触标志','#267051'),('motion','高度差加变化量','#914499')]:
        val=series(tag)
        mask=val('count')<=100
        b.plot(val('k')[mask],val('count')[mask],marker='.',color=color,label=label)
    b.axhline(100,ls=':',color='#333')
    b.set(xlim=(begin,end),ylim=(83 if i==0 else 91,103),ylabel='连续合格拍数')
    b.set_xticks(np.arange(begin,end+1,3 if not i else 2))
    if i==0:
        a.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,frameon=False)
        b.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,frameon=False)
    else:
        a.set_xlabel('控制步号');b.set_xlabel('控制步号')
for a in axes.flat:
    a.spines[['top','right']].set_visible(False)
    a.grid(alpha=.12)
fig.subplots_adjust(top=.86,bottom=.18,hspace=.26,wspace=.25,left=.075,right=.966)
fig.text(.5,.025,'首遍原始轨迹。左图标出893号第671步和17号第667步，右图虚线为切换所需的100拍。',ha='center')
fig.savefig(out/'motion.png',dpi=110)
