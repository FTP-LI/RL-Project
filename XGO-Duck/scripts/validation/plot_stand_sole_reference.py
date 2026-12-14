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
out=Path(__file__).resolve().parents[2]/'records/reports/stand-sole-reference'
with (out/'frames.csv').open() as f:rows=list(csv.DictReader(f))
fig,axs=plt.subplots(2,1,figsize=(10.8,6.7),sharex=True)
fig.subplots_adjust(left=.16,right=.95,top=.8,bottom=.17,hspace=.51)
fig.text(.16,.913,'头部与较高脚底的相对间隙',fontsize=18,color='#153753')
for ax,mode,caption in zip(axs,('ideal','dt20'),('理想关节角与真实方向','舵机刻度化关节角与每20ms更新的原厂姿态估计')):
    rr=[r for r in rows if r['mode']==mode and r['reference']=='high']
    lower=min(float(r['gap_mm']) for r in rr if r['contact']=='0')
    upper=max(float(r['gap_mm']) for r in rr if r['contact']=='1')
    ax.axvspan(lower,upper,color='#eeebdf')
    for n,(val,label,color,marker) in enumerate([('1','接触','#b15528','o'),('0','离地','#00776f','^')]):
        xs=[float(r['gap_mm']) for r in rr if r['contact']==val]
        ax.scatter(xs,[n+((i%5)-2)*.07 for i in range(len(xs))],s=34,color=color,marker=marker,alpha=.73)
    for x in [lower,upper]:ax.axvline(x,color='#938873',lw=1,ls='--')
    ax.set(yticks=[0,1],yticklabels=['接触(39拍)','离地(23拍)'],ylim=(-.42,1.46),xlim=(0,.52))
    ax.set_title(caption,loc='left',fontsize=12)
    ax.text(.99,1.07,f'重叠区间 {lower:.3f}至{upper:.3f}mm',transform=ax.transAxes,ha='right',color='#625438',fontsize=10)
axs[-1].set_xlabel('头部最低点减去较高脚底的最低点(mm)')
fig.text(.16,.045,'每个点代表一次判断。上下错开仅为便于辨认。阴影为接触与离地两类读数范围的交集。',color='#153753')
fig.savefig(out/'gap.png',dpi=116)
