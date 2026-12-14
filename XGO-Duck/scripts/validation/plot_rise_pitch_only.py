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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-only'
with (out/'layers.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['world']=='677']
with np.load(out/'pairs.npz') as f:loads=f['post_bw'];ids=f['worlds'].tolist()
fig,axes=plt.subplots(2,2,figsize=(11.3,6.9))
for ax,w,index,name,cut,trigger in zip(axes.flat,[297,439,677],[1,1,2],['头部','头部','左脚'],[152,40,388],[220,360,120]):
    for i,(c,label,style) in enumerate([('#263e57','原控制甲','-'),('#e18c2e','原控制乙','--'),('#008475','单髋输出',':')]):
        ax.plot(np.arange(130)*4,loads[i,:,ids.index(w),index],lw=1.9,c=c,label=label,ls=style)
    ax.axvline(cut,ls='--',lw=1.3,c='#aa365c')
    ax.axvline(trigger,ls=':',lw=1.6,c='#008475')
    ax.set_title(f'{w}号{name}｜甲乙载荷差{cut}ms，单髋生效{trigger}ms',fontsize=11)
    ax.set_xlabel('距第342步（ms）');ax.set_ylabel('载荷（倍体重）')
    ax.set_xlim(0,516)
ax=axes[1,1]
for k,c,title,style in [('mix_a','#263e57','原请求混合后','-'),('mix_b','#008475','新请求混合后','--'),('sent_b','#aa365c','实际下发','-')]:
    ax.plot([int(r['k']) for r in rows],[float(r[k]) for r in rows],c=c,label=title,lw=1.8,ls=style)
ax.set_title('677号左髋俯仰｜第350步起两种请求下发相同',fontsize=11)
ax.set_xlabel('控制步号');ax.set_ylabel('目标角（rad）');ax.legend(frameon=False,fontsize=9)
for a in axes.flat:
    a.spines[['top','right']].set_visible(False);a.grid(alpha=.15)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/'support.png',dpi=130)
