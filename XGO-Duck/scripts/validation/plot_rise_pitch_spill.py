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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-spill'
with (out/'samples.csv').open() as f:rows=list(csv.DictReader(f))
with (out/'onset.csv').open() as f:first={(int(x['world']),x['signal']):x['ms'] for x in csv.DictReader(f)}
fig,axes=plt.subplots(4,2,figsize=(10,8),sharex=True)
for col,w in enumerate([297,677]):
    axes[0,col].set_title(f'{w}号',pad=13,weight='bold')
    for i,(name,title) in enumerate([('knee_target','左膝目标角（rad）'),('right_target','右踝目标角（rad）'),('right_load','右脚载荷（倍体重）'),('trunk_speed','躯干角速度大小（rad/s）')]):
        ax=axes[i,col]
        for role,color,style,label in zip(['selected-first','selected-repeat','pitch-memory'],['#253858','#d07e23','#067d72'],['-','--','-'],['原控制甲','原控制乙','改左髋输入，采用全部输出']):
            points=[r for r in rows if r['role']==role and int(r['world'])==w]
            t=[int(r['ms']) for r in points];y=[float(r[name]) for r in points]
            ax.plot(t,y,style,color=color,lw=1.8,label=label,drawstyle='steps-post' if 'target' in name else 'default')
        ms=int(first[w,name]);ax.scatter(ms,y[t.index(ms)],s=36,zorder=10,c='#ab2952')
        ax.axvline(ms,ls=':',c='#ab2952')
        ax.text(.99,1.01,f'{ms}ms',ha='right',va='bottom',transform=ax.transAxes,backgroundcolor='white',c='#ab2952')
        ax.spines[['right','top']].set_visible(False);ax.grid(alpha=.15);ax.set_xlim(0,276)
        if not col:ax.set_ylabel(title)
        if i==3:ax.set_xlabel('从各自交接起算（ms）')
fig.suptitle('左髋输入变化后的关节指令与支撑',fontsize=16,y=.992)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,.96))
fig.tight_layout(rect=[.01,.01,.99,.91]);fig.savefig(out/'response.png',dpi=144)
