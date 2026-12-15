"""Compare matched contact histories over seven full ticks."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-early-wrench'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
steps=read('steps.csv')
fig,axes=plt.subplots(2,3,figsize=(13,6.5))
fig.patch.set_facecolor('#f9fbfd')
for i,(world,match) in enumerate([('439','first'),('677','repeat')]):
    for tag,attempt,color,ls in [(world,'first','#086457','-'),(world,'repeat','#249d8e','--'),('465',match,'#c45220','-')]:
        rows=[v for v in steps if v['role']=='selected-'+attempt and v['world']==tag and 0<=int(v['n'])<7]
        assert len(rows)==7
        series=([float(rows[0]['spin'])]+[float(v['next_spin']) for v in rows],
                *[np.r_[0,np.cumsum([float(v[key+'_impulse']) for v in rows])] for key in ['right','left']])
        for ax,y in zip(axes[i],series):
            ax.plot(np.arange(8)*20,y,color=color,ls=ls,marker='.',lw=2,label=tag+'号'+('首遍' if attempt=='first' else '复遍'))
            ax.set_xticks([0,40,80,120,140]);ax.grid(alpha=.11)
    axes[i,2].legend(fontsize=9,loc='upper left',bbox_to_anchor=(1,.91),frameon=False)
    for a in axes[i]:
        a.axhline(0,lw=.7,color='#354666')
for a,t in zip(axes[0],['机身竖直轴转速（rad/s）','右脚累计角冲量（mN·m·s）','左脚累计角冲量（mN·m·s）']):a.set_title(t,pad=11)
for a in axes[-1]:a.set_xlabel('接手后时间（ms）')
fig.suptitle('站立接手后的前140ms',fontsize=18,y=.98)
fig.text(.5,.885,'按旋转方向选择465号的对应记录。机身转速来自历史轨迹，双脚角冲量由4ms接触重建。',ha='center')
fig.subplots_adjust(top=.77,left=.064,right=.886,bottom=.1,hspace=.24,wspace=.24)
fig.savefig(out/'contact.png',dpi=120)
