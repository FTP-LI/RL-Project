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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-force'
def rows(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
steps=rows('steps.csv')
pairs=rows('pairs.csv')
fig,axes=plt.subplots(3,2,figsize=(12.4,8.3),sharex='col')
fig.patch.set_facecolor('#f9fbfd')
for j,(tag,title) in enumerate([('297-high','297号高载'),('439','439号')]):
    a,b,c=axes[:,j]
    for arm,name,clr in [('original-a','原控制甲','#11675f'),('alternate-a','单刻度甲','#c65022')]:
        seq=[r for r in steps if r['tag']==tag and r['arm']==arm]
        assert len(seq)==10
        a.stairs([float(r['head_N']) for r in seq],np.arange(0,41,4),color=clr,linewidth=2.2,label=name,baseline=None)
    a.set_title(title,loc='left',fontweight='bold',fontsize=14)
    a.set_ylim(-.06,1.44)
    a.legend(loc='upper right',ncol=2,frameon=False,fontsize=10)
    for rep,ls in [('a','-'),('b',':')]:
        sel=[r for r in pairs if r['tag']==tag and r['rep']==rep]
        x=[int(r['end_ms']) for r in sel]
        for ax,key,color in [(b,'rate','#154880'),(c,'pitch','#804480')]:
            ax.plot([0]+x,[0]+[float(r[key]) for r in sel],color=color,ls=ls,lw=1.8,marker='o' if rep=='a' else 'x',ms=6 if rep=='b' else 4)
    for ax in (a,b,c):
        ax.axvspan(12,16,facecolor='#f8dfa1',alpha=.6,zorder=0)
        ax.set_xlim(0,40);ax.set_xticks(range(0,41,4));ax.grid(axis='y',alpha=.2)
        ax.axhline(0,color='#8297a6',linewidth=.65,zorder=0)
    c.set_xlabel('发出指令后的时间（ms）')
    b.set_ylim(-.10,.10);c.set_ylim(-.145,.145)
    a.set_ylabel('下颌竖向力（N）');b.set_ylabel('颈部转速差（rad/s）');c.set_ylabel('躯干俯仰转速差（rad/s）')
    for ax,key in [(b,'rate'),(c,'pitch')]:
        y=float(next(r[key] for r in pairs if r['tag']==tag and r['rep']=='a' and r['end_ms']=='16'))
        ax.annotate(f'{y:+.4f}',xy=(16,y),xytext=(18,y+(0.028 if y<=0 else -.039)),color='#163451',fontsize=10,
             bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=1.8),arrowprops=dict(arrowstyle='-',color='#475e75'))
fig.suptitle('调颈后，哪一拍的接触发生了变化？',fontweight='bold',fontsize=18,y=.976)
fig.text(.5,.91,'黄色区域为12至16ms。转速差按单刻度组减原控制计算，圆点为甲、叉号为乙。两遍接近时标记会重叠。',ha='center',fontsize=11)
fig.subplots_adjust(top=.836,bottom=.08,hspace=.19,wspace=.23,left=.095,right=.974)
fig.savefig(out/'balance.png',dpi=130)
