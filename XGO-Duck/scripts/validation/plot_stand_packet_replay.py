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
dest=base/'stand-packet-replay'
stats=table(dest/'summary.csv')
fig,axes=plt.subplots(1,2,layout='constrained',figsize=(10,3.55))
pairs=[('quantized','truth'),('ema20','quantized'),('ema10','ema20'),('ema10_hold','ema10'),('ema10_late','ema10')]
for j,(key,title) in enumerate([('mae','平均绝对差(mrad)'),('max_error','最大绝对差(mrad)')]):
    for i,mode in enumerate(['isolated','recursive']):
        vals=[1000*float(next(z[key] for z in stats if (z['source'],z['reference'])==pair and z['mode']==mode)) for pair in pairs]
        bars=axes[j].barh(np.arange(5)+.34*(i-.5),vals,.32,color=[A,B][i],label=['逐拍重置','连续递推'][i])
        axes[j].bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
    axes[j].set(yticks=np.arange(5),yticklabels=['仅速度取整','增加速度滤波','20ms改为10ms','插值改为沿用','读数晚10ms'] if not j else [],title=title)
    axes[j].invert_yaxis();axes[j].margins(x=.22);style(axes[j])
axes[0].legend(frameon=False,loc='upper right')
fig.savefig(dest/'memory.png',dpi=128)
