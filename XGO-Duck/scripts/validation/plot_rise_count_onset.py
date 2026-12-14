"""Read only archived groups. Plot the original wait and the geometry failure separately."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
base=Path(__file__).resolve().parents[2]/'records/reports'
def table(f):
    with f.open() as src:return list(csv.DictReader(src))
A='#006d7a';B='#b04b0a'
def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.13)
out=base/'rise-count-onset'
fig,ax=plt.subplots(2,2,figsize=(11.5,7.1),layout='constrained')
colors=['#1e5c92','#ba600e','#00826a']
for i,(role,label) in enumerate(zip(['selected-first','selected-repeat','velocity-counts'],['原控制甲','原控制乙','转速量化'])):
    def get(name):return [r for r in table(out/name) if r['role']==role]
    def show(p,x,y):
        p.plot(x,y,color=colors[i],lw=1.7 if i==2 else 1.45,ls=['-','--','-'][i],marker=['o','^','s'][i],ms=4.5,markerfacecolor='white',label=label)
        style(p)
    packet=[r for r in get('gates.csv') if r['world']=='439' and 352<=int(r['k'])<=360]
    show(ax[0,0],[int(r['k']) for r in packet],[float(r['head_bw']) for r in packet])
    feet=[r for r in get('sole.csv') if 160<=int(r['ms'])<=180]
    show(ax[0,1],[int(r['ms']) for r in feet],[float(r['y_plus']) for r in feet])
    tick=[r for r in get('ticks.csv') if 160<=int(r['ms'])<=204]
    show(ax[1,0],[int(r['ms']) for r in tick],[float(r['left']) for r in tick])
    packet=[r for r in get('ticks.csv') if 140<=int(r['ms'])<=280 and int(r['ms'])%20==4]
    show(ax[1,1],[int(r['control']) for r in packet],[float(r['left_knee_target']) for r in packet])
for p,title,unit,xx in zip(ax.flat,['439号头部载荷','297号左脚局部正向端高度','297号左脚载荷','297号左膝目标角'],['头部载荷 / 体重','相对地面高度 (mm)','左脚载荷 / 体重','目标角 (rad)'],['控制步','距第348步 (ms)','距第348步 (ms)','控制步']):
    p.set_title(title,fontsize=12);p.set_ylabel(unit);p.set_xlabel(xx)
ax[0,0].axvspan(355,356,color='#e5bc72',alpha=.16)
ax[0,1].axhline(0,color='#444444',ls=':',lw=1);ax[0,1].axvline(172,color='grey',ls=':')
ax[0,1].set_xticks(range(160,181,4));ax[1,0].set_xticks(range(160,205,4));ax[1,0].axvline(176,color='grey',ls=':')
ax[1,1].set_xticks(range(355,362));ax[1,1].legend(loc='upper right',ncol=3,fontsize=9,frameon=False)
fig.savefig(out/'onset.png',dpi=130)
