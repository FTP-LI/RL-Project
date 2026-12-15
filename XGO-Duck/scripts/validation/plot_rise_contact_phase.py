"""Align pre-solve geometry, solved loads, and post-update observations."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-contact-phase'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
head=read('head.csv')
diff=read('changes.csv')
fig,axes=plt.subplots(3,1,figsize=(10.2,7.6),sharex=True)
fig.patch.set_facecolor('#f9fbfd')
blue,orange,teal,purple='#175799','#b94724','#117865','#714b8b'
for code,label,col,mark in [('alternate-a','3拍甲',blue,'o'),('alternate-b','3拍乙',orange,'x'),('legacy-a','1拍甲',teal,'+'),('legacy-b','1拍乙',purple,'1')]:
    seq=[r for r in head if r['tag']=='677' and r['arm']==code and 88<=int(r['end_ms'])<=132]
    xs=[int(r['end_ms']) for r in seq]
    for ax,key,mul in zip(axes,['before_um','head_bw','rotation_mm_s'],[1,100,1]):
        ax.plot(xs,[float(r[key])*mul for r in seq],color=col,label=label,lw=1.75 if code.startswith('alternate') else .95,linestyle='-' if code.startswith('alternate') else '--',marker=mark,ms=5)
for ax,label in zip(axes,['求解前头部间隙（μm）','求解头部载荷（%体重）','躯干转动贡献（mm/s）']):
    ax.set_ylabel(label);ax.grid(alpha=.2)
    ax.axvspan(102,106,color='#eec177',alpha=.24);ax.axvspan(114,118,color='#cb8bac',alpha=.22)
    ax.axhline(0,color='#455461',lw=.8)
axes[0].legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False)
axes[-1].set_xticks(xs);axes[-1].set_xlabel('677号 · 距第347步的时间（按4ms求解结束时刻排列）')
fig.tight_layout();fig.savefig(out/'head.png',dpi=148)
plt.close(fig)
left=[v for v in read('left.csv') if v['arm']=='alternate-a' and 411<=int(v['k'])<=415]
boundary=[v for v in read('timing.csv') if v['part']=='left' and v['tag']=='297' and v['arm']=='alternate-a' and 412<=int(v['k'])<=416]
fig,axes=plt.subplots(3,1,figsize=(10.2,7.4),sharex=True)
fig.patch.set_facecolor('#f9fbfd')
x=np.array([int(v['k'])+int(v['ms_end'])/20 for v in left])
axes[0].plot(x,[float(v['before_um']) for v in left],label='求解前',color=blue,marker='o',ms=4)
axes[0].plot(x,[float(v['after_um']) for v in left],label='更新后',color=orange,marker='x')
axes[1].plot(x,[float(v['left_bw'])*100 for v in left],label='求解载荷',marker='o',color=blue,ms=4)
axes[1].scatter([int(v['k']) for v in boundary],[100*float(v['next_bw']) for v in boundary],label='下一拍重算',color=orange,marker='x',s=75)
for key,label,col in [('knee_mm_s','左膝',blue),('ankle_mm_s','左踝',purple),('spin_mm_s','躯干转动',teal),('start_mm_s','合计',orange)]:
    axes[2].plot(x,[float(v[key]) for v in left],label=label,lw=1.8 if label=='合计' else 1.2,color=col)
for ax,label in zip(axes,['左脚间隙（μm）','左脚载荷（%体重）','竖直速度（mm/s）']):
    ax.set_ylabel(label);ax.grid(alpha=.2)
    for k in [413,414,415]:ax.axvspan(k-.07,k+.07,color='#eec177',alpha=.36)
    ax.axhline(0,color='#455461',lw=.8)
    ax.legend(loc='upper left',ncol=4,frameon=True,fontsize=9)
    lo,hi=ax.get_ylim();ax.set_ylim(lo,hi+.23*(hi-lo))
axes[-1].set_xticks(range(411,417));axes[-1].set_xlabel('297号3拍甲 · 控制步号（每个整数对应上一拍最后一次求解结束）')
fig.tight_layout();fig.savefig(out/'left.png',dpi=148)
