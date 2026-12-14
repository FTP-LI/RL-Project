"""Show the actual geometry at the previous and refreshed states on the same scale."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/stand-packet-clock'
with (out/'summary.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['scope']=='through_entry']
fig,axes=plt.subplots(1,3,figsize=(10.6,3.5))
x=np.arange(4)
for j,(ax,field,title) in enumerate(zip(axes,['missed','extra','uncertain'],['39拍接触中漏报','23拍离地中误报','62拍中判断有分歧'])):
    styles=[('stale','不外推','#435470'),('packet','按打包时间','#da7f2d'),('imu','按惯性时间','#007573')] if j<2 else [('agree','三种判断有分歧','#96476a')]
    for k,(name,label,color) in enumerate(styles):
        vals=[int(r[field]) for r in rows if r['method']==name]
        b=ax.bar(x+.25*(k-(len(styles)-1)/2),vals,.24 if j<2 else .52,label=label,color=color)
        ax.bar_label(b,padding=2,fontsize=9)
    ax.set_title(title);ax.spines[['top','right']].set_visible(False);ax.set_ylim(0,[39,27,62][j])
    ax.set_xticks(x,['0','4','12','16']);ax.set_xlabel('惯性采样早于打包的时间（ms）')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center')
fig.tight_layout(rect=[0,0,1,.87]);fig.savefig(out/'clock.png',dpi=145)
