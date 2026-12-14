"""Separate missed contacts from false contacts at handoff."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/stand-feedback-sensitivity'
with (out/'summary.csv').open() as f:rows={r['case']:r for r in csv.DictReader(f) if r['scope']=='through_entry'}
labels={'base':'基准','roll-0.1':'横滚偏差−0.1°','roll+0.1':'横滚偏差+0.1°','pitch-0.1':'俯仰偏差−0.1°','pitch+0.1':'俯仰偏差+0.1°','joint4':'关节额外晚4ms','joint8':'关节额外晚8ms','joint12':'关节额外晚12ms','transit0':'传输0ms','transit8':'传输8ms','jitter0':'抖动从0ms开始','jitter1':'抖动从4ms开始','jitter2':'抖动从8ms开始'}
fig,axes=plt.subplots(1,2,figsize=(9.4,5.5),dpi=118)
y=np.arange(len(labels))
for i,(ax,n,cap,col) in enumerate(zip(axes,['missed','false_contact'],[39,23],['#bb5027','#27618a'])):
    counts=[int(rows[k][n]) for k in labels]
    for start,end in [(.5,4.5),(7.5,9.5)]:ax.axhspan(start,end,color='#f1f4f7',zorder=0)
    ax.barh(y,counts,height=.56,color=col,zorder=2)
    for k,v in enumerate(counts):ax.text(v+cap*.023,k,str(v),va='center',fontsize=10)
    ax.set(xlim=(0,1.115*cap),ylim=(len(y)-.5,-.5),yticks=y,yticklabels=list(labels.values()) if i==0 else ['']*len(y))
    ax.set_xticks([0,10,20,30,39] if i==0 else [0,5,10,15,20,23])
    ax.set_title(['漏报接触（共39拍接触）','误报接触（共23拍离地）'][i],fontsize=13)
    ax.spines[:].set_visible(False);ax.grid(axis='x',color='#d8dfe5',lw=.6);ax.tick_params(length=0,pad=5)
fig.suptitle('交接窗口内的头部接触判断',fontsize=16)
fig.subplots_adjust(top=.855,bottom=.134,left=.172,right=.973,wspace=.11)
fig.text(.5,.022,'基准按4ms外推。抖动按0、4、8ms循环。两栏分母不同，数字均为拍数。',ha='center',fontsize=10)
fig.savefig(out/'feedback.png')
