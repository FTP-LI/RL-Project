"""Display native solver evidence without interpolating contact flags."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-restore-steps'
with (out/'ticks.csv').open() as f:rows=[r for r in csv.DictReader(f) if int(r['world'])==223]
def v(k):return np.array([float(r[k]) if r[k] else np.nan for r in rows])
time=v('ms')
fig,axes=plt.subplots(4,1,figsize=(10,9),layout='constrained')
fig.suptitle('223号｜同一关节目标下的两遍原控制',fontsize=17)
for ax,name,key,unit in [(axes[0],'执行器关节力矩差','actuator_diff','N·m'),(axes[1],'躯干角速度差','body_diff','rad/s')]:
    ax.plot(time,v(key),color='#126989',lw=1.35)
    ax.set_yscale('symlog',linthresh=1e-8);ax.set_ylabel(unit)
    ax.set_title(name+'（逐轴绝对差的最大值）',loc='left')
    ax.set_xlim(0,900)
    ax.axvspan(480,580,color='#df8234',alpha=.12)
axes[1].axhline(2e-5,color='#b4500f',ls='--',label='复查线 0.00002rad/s')
axes[1].legend(frameon=False,loc='lower right')
for ax,side,title in [(axes[2],'left','左脚'),(axes[3],'right','右脚')]:
    for group,name,color in [('a','原控制甲','#006e80'),('b','原控制乙','#b34b14')]:
        ax.plot(time,v(side+'_'+group),color=color,marker='.',ms=7,label=name+'（积分）')
        ax.scatter(time,v('begin_bw_'+side+'_'+group),s=45,marker='x',color=color,label=name+'（刷新）')
    ax.set_title(title+'载荷｜第199至204步',loc='left');ax.set_xlim(480,580);ax.set_ylim(-.03,.76)
    ax.set_ylabel('体重倍数');ax.axhline(.1,ls=':',color='#787878')
    ax.set_xticks(range(480,581,10))
axes[2].legend(ncol=4,fontsize=9,loc='upper left',frameon=False)
for ax in axes:
    ax.grid(alpha=.14);ax.spines[['top','right']].set_visible(False)
axes[-1].set_xlabel('第175步恢复后的时间（ms）')
fig.savefig(out/'solver.png',dpi=118)
plt.close(fig)
dest=out.parent/'stand-package-blend'
with (dest/'packets.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['world']=='223' and r['role']=='selected-first']
fig,ax=plt.subplots(figsize=(9.4,4.6),layout='constrained')
for key,title,col,sty in [('rise','起身侧目标','#00818e','--'),('stand','站立侧目标','#9c7ac2',':'),('mix','混合值','#bf510c','-.'),('final','最终目标','#124381','-')]:
    ax.plot(v('step'),v('right_hip_'+key),label=title,color=col,ls=sty,lw=2,marker='.' if key=='final' else None)
ax.set_title('223号原控制甲｜右髋俯仰目标的交接',fontsize=15)
ax.axvline(353,color='#b2624a',ls=':',lw=1);ax.set_xlim(347,371);ax.set_xticks(range(347,372,2))
ax.set_ylabel('目标角（rad）');ax.set_xlabel('仿真步号');ax.grid(alpha=.2)
ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.1),frameon=False)
fig.savefig(dest/'blend.png',dpi=125)
